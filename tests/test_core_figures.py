import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from hotdust_clock.figures.fig1 import (  # noqa: E402
    SCHEMATIC_SEED,
    render_fig1,
    schematic_curves,
)
from hotdust_clock.figures.fig5 import bin_median_log_cf, render_fig5  # noqa: E402

# Frozen from the production schematic (identical artists).
ACTIVITY_SUM = 1930.5391175086197
ACTIVITY_MAX = 1.148687842204567


def test_schematic_curves_frozen():
    t, activity, cf = schematic_curves(SCHEMATIC_SEED)
    assert t.shape == activity.shape == cf.shape == (6000,)
    assert activity.sum() == pytest.approx(ACTIVITY_SUM, rel=1e-12)
    assert activity.max() == pytest.approx(ACTIVITY_MAX, rel=1e-12)
    assert np.all(np.diff(cf) <= 0)
    assert cf[0] == 1.0 and cf[-1] == 0.0


def test_render_fig1(tmp_path):
    path = render_fig1(tmp_path / "fig1.pdf", usetex=False)
    assert path.stat().st_size > 0


def test_fig5_ticks_are_bin_medians(tmp_path):
    rng = np.random.default_rng(0)
    n_bins = 4
    bin_id = np.repeat(np.arange(n_bins), 50)
    log_cf = rng.normal(size=bin_id.size) + 0.1 * bin_id
    med = bin_median_log_cf(bin_id, log_cf, n_bins=n_bins)
    np.testing.assert_array_equal(
        med, [np.median(log_cf[bin_id == i]) for i in range(n_bins)]
    )
    z, lbol, mbh = (rng.normal(size=bin_id.size) for _ in range(3))
    path = render_fig5(
        bin_id, z, lbol, mbh, log_cf, tmp_path / "fig5.pdf", n_bins=n_bins, usetex=False
    )
    assert path.stat().st_size > 0
