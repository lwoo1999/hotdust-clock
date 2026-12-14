"""Invariants of equal-count bins and the per-bin median log CF."""

import numpy as np
import pandas as pd
import pytest
from qsokit.errors import ContractError

from hotdust_clock.sample.bins import (
    assign_equal_n,
    assign_fir_main8,
    assign_fir_zmatch,
    assign_fir_zsplit,
    assign_oii,
    bin_log_cf_median,
)
from hotdust_clock.sample.table import LOG_CF_K_FIR, LOG_CF_K_OII, OUT_OF_SAMPLE


def _frame(values, *, z=None, key="log_cf_k_oii"):
    values = np.asarray(values, dtype=float)
    n = values.size
    if z is None:
        z = np.linspace(0.4, 1.9, n)
    data = {
        "source_id": [f"sdss:{i + 1}-52000-{i + 1}" for i in range(n)],
        "z": np.asarray(z, dtype=float),
        "log_cf": values.copy(),
        LOG_CF_K_OII: values.copy(),
        LOG_CF_K_FIR: values.copy(),
    }
    data[key] = values.copy()
    return pd.DataFrame(data)


def test_hand_ranked_example():
    frame = _frame([1.0, 3.0, 2.0, 5.0, 4.0])
    mask = np.ones(5, dtype=bool)
    bins = assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=2)
    assert bins.dtype == np.int32
    np.testing.assert_array_equal(bins, [0, 0, 0, 1, 1])
    med = bin_log_cf_median(frame["log_cf"], bins, n_bins=2)
    np.testing.assert_array_equal(med, [2.0, 4.5])


def test_unmasked_rows_stay_out_and_do_not_move_the_ranks():
    frame = _frame([1.0, 9.0, 3.0, 2.0, 5.0, 4.0])
    mask = np.array([True, False, True, True, True, True])
    bins = assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=2)
    assert bins[1] == OUT_OF_SAMPLE
    np.testing.assert_array_equal(bins, [0, OUT_OF_SAMPLE, 0, 0, 1, 1])


def test_occupied_bin_sizes_differ_by_at_most_one():
    frame = _frame(np.arange(10, dtype=float))
    mask = np.ones(10, dtype=bool)
    bins = assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=3)
    counts = np.bincount(bins, minlength=3)
    assert counts.max() - counts.min() <= 1
    assert counts.sum() == 10


def test_ties_keep_input_order():
    frame = _frame([1.0, 1.0])
    mask = np.ones(2, dtype=bool)
    bins = assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=2)
    np.testing.assert_array_equal(bins, [0, 1])


def test_oii_and_fir_rank_their_own_residual():
    frame = _frame([1.0, 2.0, 3.0, 4.0])
    frame[LOG_CF_K_FIR] = [4.0, 3.0, 2.0, 1.0]
    mask = np.ones(4, dtype=bool)
    oii = assign_oii(frame, mask=mask, n_bins=2)
    fir = assign_fir_main8(frame, mask=mask, n_bins=2)
    np.testing.assert_array_equal(oii, [0, 0, 1, 1])
    np.testing.assert_array_equal(fir, [1, 1, 0, 0])


def test_zmatch_is_an_open_interval_then_equal_n():
    z = np.array([0.8, 0.9, 1.0, 1.2, 1.3, 1.5])
    frame = _frame([6.0, 1.0, 2.0, 3.0, 4.0, 5.0], z=z)
    in_fir = np.ones(6, dtype=bool)
    bins = assign_fir_zmatch(frame, in_fir=in_fir, z_lo=0.8, z_hi=1.3, n_bins=2)
    assert bins[0] == OUT_OF_SAMPLE
    assert bins[4] == OUT_OF_SAMPLE
    assert bins[5] == OUT_OF_SAMPLE
    ranked = bins[(z > 0.8) & (z < 1.3)]
    np.testing.assert_array_equal(ranked, [0, 0, 1])


def test_zmatch_ignores_rows_outside_the_fir_mask():
    z = np.array([1.0, 1.1, 1.2])
    frame = _frame([1.0, 2.0, 3.0], z=z)
    in_fir = np.array([True, False, True])
    bins = assign_fir_zmatch(frame, in_fir=in_fir, z_lo=0.8, z_hi=1.3, n_bins=2)
    np.testing.assert_array_equal(bins, [0, OUT_OF_SAMPLE, 1])


def test_zsplit_puts_the_median_in_the_low_half():
    z = np.array([1.0, 2.0, 2.0, 3.0])
    frame = _frame([4.0, 1.0, 3.0, 2.0], z=z)
    in_fir = np.ones(4, dtype=bool)
    bins = assign_fir_zsplit(frame, in_fir=in_fir, n_per_half=1)
    # median z is 2; three rows are low (bin 0) and one is high (bin 1).
    np.testing.assert_array_equal(bins, [0, 0, 0, 1])


def test_zsplit_bins_each_half_separately():
    z = np.array([0.5, 0.6, 1.5, 1.6])
    frame = _frame([2.0, 1.0, 4.0, 3.0], z=z)
    in_fir = np.array([True, True, True, False])
    bins = assign_fir_zsplit(frame, in_fir=in_fir, n_per_half=2)
    # In-sample z median is 0.6. Low half: z=0.5 (value 2) and z=0.6 (value 1).
    np.testing.assert_array_equal(bins, [1, 0, 2, OUT_OF_SAMPLE])


def test_empty_mask_and_empty_bin_median():
    frame = _frame([1.0, 2.0])
    mask = np.zeros(2, dtype=bool)
    bins = assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=2)
    np.testing.assert_array_equal(bins, [OUT_OF_SAMPLE, OUT_OF_SAMPLE])
    med = bin_log_cf_median(frame["log_cf"], bins, n_bins=2)
    assert np.isnan(med).all()
    split = assign_fir_zsplit(frame, in_fir=mask, n_per_half=2)
    np.testing.assert_array_equal(split, [OUT_OF_SAMPLE, OUT_OF_SAMPLE])


def test_out_of_sample_rows_do_not_enter_the_median():
    log_cf = np.array([1.0, 100.0, 3.0])
    bins = np.array([0, OUT_OF_SAMPLE, 0])
    med = bin_log_cf_median(log_cf, bins, n_bins=1)
    np.testing.assert_array_equal(med, [2.0])


def test_nonfinite_rank_key_and_bad_mask_are_refused():
    frame = _frame([1.0, np.nan])
    mask = np.ones(2, dtype=bool)
    with pytest.raises(ContractError):
        assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII, n_bins=1)
    with pytest.raises(ContractError):
        assign_fir_zmatch(
            frame, in_fir=np.ones(2, dtype=int), z_lo=0.8, z_hi=1.3, n_bins=1
        )
    with pytest.raises(ContractError):
        assign_fir_zsplit(frame, in_fir=np.ones(2, dtype=bool), n_per_half=0)
    with pytest.raises(TypeError):
        assign_equal_n(frame, mask=mask, key=LOG_CF_K_OII)


def test_n_bins_is_required_for_the_median():
    with pytest.raises(TypeError):
        bin_log_cf_median(np.array([1.0]), np.array([0]))
    with pytest.raises(ContractError):
        bin_log_cf_median(np.array([1.0]), np.array([0, 0]), n_bins=1)
