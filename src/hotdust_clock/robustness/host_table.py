"""Convert verified host-injection checkpoints into the export table."""

from pathlib import Path

import pandas as pd

from hotdust_clock.oii.checkpoints import read_record, unit_path
from hotdust_clock.sample.table import SOURCE_ID


def host_checkpoint_table(directory, units, *, n_draws):
    """Convert a complete set of expected, input-hash-verified host units.

    Failed units are represented for each draw with status ``error``. Missing
    or stale units are rejected; the caller must supply the independently
    reconstructed input contracts rather than trusting hashes in the files.
    """
    if n_draws < 1:
        raise ValueError("n_draws must be positive")
    directory = Path(directory)
    units = list(units)
    if not units or len({u.key for u in units}) != len(units):
        raise ValueError("expected unique, nonempty host units")
    rows = []
    for unit in sorted(units, key=lambda u: u.key):
        if not unit.key.startswith("host:") or not unit.key[5:]:
            raise ValueError(f"invalid host key: {unit.key}")
        sid = unit.key[5:]
        record = read_record(unit_path(directory, unit.key), unit)
        if record is None:
            raise ValueError(f"missing checkpoint: {unit.key}")
        for draw in range(n_draws):
            row = {SOURCE_ID: sid, "scenario_id": f"scatter_d{draw}"}
            if record["status"] == "error":
                row.update(
                    status="error", log_cf=None, log_l5100=None, log_mstar_injected=None
                )
            else:
                try:
                    item = record["result"][f"draw:{draw}"]
                    fit = item["fit"]
                    if (
                        item["draw_id"] != draw
                        or fit["source_id"] != sid
                        or fit["status"] != "ok"
                    ):
                        raise ValueError("draw or fit identity mismatch")
                    row.update(
                        status=fit["status"],
                        log_cf=fit["log_cf"],
                        log_l5100=fit["log_l5100"],
                        log_mstar_injected=item["host_log_mass_injected"],
                    )
                except (KeyError, TypeError) as exc:
                    raise ValueError(
                        f"invalid checkpoint draw: {unit.key}, {draw}"
                    ) from exc
            rows.append(row)
    return pd.DataFrame(rows)
