"""Atomic per-unit checkpoints for restartable scientific calculations."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

import numpy as np
from qsokit.parallel import pdeathsig, worker_affinity_report, worker_pool


@dataclass(frozen=True)
class Unit:
    """One independently restartable calculation."""

    key: str
    input_hash: str
    payload: object


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _bytes(value):
    return json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=True
    ).encode()


def digest(value):
    """Hash a canonical representation of the complete unit input."""
    return hashlib.sha256(_bytes(value)).hexdigest()


def scientific_signature(modules):
    """Identify scientific code and numerical library versions used in a unit."""
    from qsokit.hashing import file_sha256

    versions = {}
    for name in ("numpy", "scipy", "qsokit", "emcee", "astropy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return {
        "versions": versions,
        "python": platform.python_version(),
        "code": {
            module.__name__: file_sha256(Path(module.__file__)) for module in modules
        },
    }


def unit_path(directory, key):
    """Map arbitrary source identifiers to safe, collision-resistant filenames."""
    return Path(directory) / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_record(path, unit):
    """Validate identity, inputs, status and result checksum before reuse."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
        if record["key"] != unit.key or record["input_hash"] != unit.input_hash:
            raise ValueError("checkpoint input or identity changed")
        if record["status"] not in ("ok", "error"):
            raise ValueError("invalid checkpoint status")
        if digest(record["result"]) != record["result_hash"]:
            raise ValueError("checkpoint result checksum mismatch")
        return record
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid checkpoint: {path.name}") from exc


_WORK = None
_STATE = None
_INIT_ERROR = None


def _initialize(work, initializer, initargs):
    global _WORK, _STATE, _INIT_ERROR
    pdeathsig()
    _WORK = work
    try:
        _STATE = initializer(*initargs) if initializer is not None else None
        _INIT_ERROR = None
    except Exception as exc:
        _STATE = None
        _INIT_ERROR = f"worker initialization failed: {type(exc).__name__}: {exc}"


def _execute(unit):
    try:
        if _INIT_ERROR is not None:
            raise RuntimeError(_INIT_ERROR)
        result = _WORK(unit.payload, _STATE)
        return unit, "ok", _jsonable(result)
    except Exception as exc:
        return (
            unit,
            "error",
            {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )


def run_units(
    units, directory, *, work, n_proc, initializer=None, initargs=(), max_new=None
):
    """Run and atomically record units; valid failures are retried on restart.

    A stale or damaged checkpoint is never overwritten; it is reported as a
    conflict and other units continue. ``max_new`` limits submissions for
    controlled interruption or small-scale testing.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (directory / ".job.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another job is using this checkpoint directory"
            ) from exc
        try:
            return _run_locked(
                units,
                directory,
                work=work,
                n_proc=n_proc,
                initializer=initializer,
                initargs=initargs,
                max_new=max_new,
            )
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _run_locked(units, directory, *, work, n_proc, initializer, initargs, max_new):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if "KMP_AFFINITY" in os.environ:
        raise ValueError("KMP_AFFINITY must not be set when launching the pool")
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if os.environ.get(variable) != "1":
            raise ValueError(f"launch environment must set {variable}=1")
    units = list(units)
    keys = [u.key for u in units]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate unit keys")
    pending, conflicts, skipped = [], [], []
    for unit in units:
        try:
            record = read_record(unit_path(directory, unit.key), unit)
        except (ValueError, OSError) as exc:
            conflicts.append({"key": unit.key, "error": str(exc)})
            continue
        if record is not None and record["status"] == "ok":
            skipped.append(unit.key)
        else:
            pending.append(unit)
    if max_new is not None:
        if max_new < 0:
            raise ValueError("max_new must be nonnegative")
        pending = pending[:max_new]
    successes, failures = [], []
    if pending:
        with worker_pool(
            n_proc,
            blas_threads=1,
            initializer=_initialize,
            initargs=(work, initializer, initargs),
        ) as pool:
            affinity = worker_affinity_report(pool)
            _atomic_json(directory / "worker_affinity.json", affinity)
            print(
                json.dumps({"event": "worker_affinity", "workers": affinity}),
                flush=True,
            )
            started = time.monotonic()
            for unit, status, result in pool.imap_unordered(
                _execute, pending, chunksize=1
            ):
                record = {
                    "version": 1,
                    "key": unit.key,
                    "input_hash": unit.input_hash,
                    "status": status,
                    "result": result,
                    "result_hash": digest(result),
                }
                _atomic_json(unit_path(directory, unit.key), record)
                (successes if status == "ok" else failures).append(unit.key)
                done = len(successes) + len(failures)
                elapsed = time.monotonic() - started
                print(
                    json.dumps(
                        {
                            "event": "unit",
                            "key": unit.key,
                            "status": status,
                            "done": done,
                            "total": len(pending),
                            "elapsed_s": elapsed,
                            "units_per_second": done / elapsed if elapsed > 0 else None,
                        }
                    ),
                    flush=True,
                )
    else:
        affinity = []
    return {
        "completed": successes,
        "failed": failures,
        "skipped": skipped,
        "conflicts": conflicts,
        "worker_affinity": affinity,
    }
