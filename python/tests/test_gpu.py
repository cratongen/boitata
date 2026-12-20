import boitata as bt
import numpy as np
import pytest


def test_gpu_introspection_and_default_device():
    assert bt.default_device() == "cpu"
    info = bt.gpu_info()
    assert bt.gpu_available() == (info is not None)
    if info is not None:
        assert isinstance(info["name"], str) and len(info["name"]) > 0
        assert info["max_storage_buffer_binding_size"] >= 128 << 20
    try:
        bt.set_default_device("auto")
        assert bt.default_device() == "auto"
        bt.set_default_device("gpu")
        assert bt.default_device() == "gpu"
    finally:
        bt.set_default_device("cpu")
    assert bt.default_device() == "cpu"
    with pytest.raises(bt.InvalidInput, match="unknown device"):
        bt.set_default_device("tpu")


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_turning_bands_gpu_matches_cpu_and_is_deterministic():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 100.0, size=(80, 3))
    coords[:, 2] = 0.0
    vals = 2.0 + np.sin(coords[:, 0] / 20.0) + 0.4 * np.cos(coords[:, 1] / 25.0)
    grid = bt.BlockModel((0.0, 0.0), (5.0, 5.0), (20, 20))
    vg = bt.Variogram([("spherical", 0.9, 30.0)], nugget=0.1)
    tb = bt.TurningBands(vg, bands=300, search=bt.Search(radius=60.0, max_samples=20)).fit(coords, vals)

    a = tb.simulate(grid, n=64, seed=42, cutoffs=[1.8, 2.4], keep=[0, 10], device="gpu")
    b = tb.simulate(grid, n=64, seed=42, cutoffs=[1.8, 2.4], keep=[0, 10], device="gpu")
    cpu = tb.simulate(grid, n=64, seed=42, cutoffs=[1.8, 2.4], device="cpu")

    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.variance, b.variance)
    np.testing.assert_array_equal(a.realizations, b.realizations)
    assert a.realizations.shape == (2, len(grid))
    assert np.mean(np.abs(a.mean - cpu.mean)) < 0.12

    with pytest.raises(bt.InvalidInput, match="quantiles"):
        tb.simulate(grid, n=8, seed=1, quantiles=[0.5], device="gpu")
    auto_q = tb.simulate(grid, n=8, seed=1, quantiles=[0.5], device="auto")
    assert auto_q.quantile_values.shape == (len(grid), 1)


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_sgs_and_sis_gpu_honors_data_and_is_deterministic():
    grid = bt.BlockModel((0.0, 0.0), (4.0, 4.0), (20, 20))
    idx = np.arange(0, len(grid), 11)
    coords = grid.coords[idx]
    vals = 3.0 + np.sin(coords[:, 0] / 15.0)
    vg = bt.Variogram([("spherical", 0.95, 25.0)], nugget=0.05)
    search = bt.Search(radius=40.0, max_samples=16)

    sgs = bt.SGS(vg, search).fit(coords, vals)
    g1 = sgs.simulate(grid, n=32, seed=5, cutoffs=[2.8], keep=[0, 5], device="gpu")
    g2 = sgs.simulate(grid, n=32, seed=5, cutoffs=[2.8], keep=[0, 5], device="gpu")
    np.testing.assert_array_equal(g1.mean, g2.mean)
    np.testing.assert_array_equal(g1.realizations, g2.realizations)
    np.testing.assert_allclose(g1.realizations[:, idx], np.tile(vals, (2, 1)), atol=1e-4)

    cats = (idx % 3).astype(int)
    sis = bt.SIS([vg, vg, vg], search).fit(coords, cats)
    c1 = sis.simulate(grid, n=32, seed=5, keep=[0, 5], device="gpu")
    c2 = sis.simulate(grid, n=32, seed=5, keep=[0, 5], device="gpu")
    np.testing.assert_array_equal(c1.probabilities, c2.probabilities)
    np.testing.assert_array_equal(c1.realizations, c2.realizations)
    np.testing.assert_array_equal(c1.realizations[:, idx], np.tile(cats, (2, 1)))
    assert c1.proportions.shape == (32, 3)


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_snesim_gpu_wave_and_multipath():
    channels = {"shape": "channel", "code": 1, "proportion": 0.25, "width": 5.0, "azimuth": (80, 100)}
    ti = bt.object_training_image(bt.BlockModel((0, 0), (1, 1), (64, 64)), [channels], seed=3)
    grid = bt.BlockModel((0, 0), (1, 1), (40, 40))
    rows = np.arange(0, len(grid), 29)
    coords = grid.coords[rows]
    codes = ti["facies"][rows].astype(int)

    s = bt.SNESIM(ti, "facies", template_size=20, n_levels=2).fit(coords, codes)
    a = s.simulate(grid, n=32, seed=1, keep=[0, 15], device="gpu", mode="wave", n_paths=2)
    b = s.simulate(grid, n=32, seed=1, keep=[0, 15], device="gpu", mode="wave", n_paths=2)
    np.testing.assert_array_equal(a.probabilities, b.probabilities)
    np.testing.assert_array_equal(a.realizations, b.realizations)
    np.testing.assert_array_equal(a.realizations[:, rows], np.tile(codes, (2, 1)))
    assert abs(a.proportions[:, 1].mean() - np.mean(ti["facies"] == 1)) < 0.1


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_gpu_variogram_and_histogram_reproduction():
    """Theory check: GPU Turning Bands and GPU SGS reproduce the model variogram and data distribution."""
    samples = bt.datasets.clustered_metal_survey()
    xy, v = samples.coords, samples["V"]
    grid = bt.BlockModel(origin=(0.5, 0.5), size=(5, 5), count=(52, 60))
    weights = bt.cell_declustering(xy, v, sizes=np.arange(2.5, 102.5, 2.5)).weights
    y = bt.NormalScore(tails=(0.0, v.max())).fit_transform(v, weights=weights)
    vg = bt.experimental_variogram(xy, y, 10.0, 120.0, azimuth=170).fit("spherical").standardized()

    tb = bt.TurningBands(vg, bands=400).fit(samples, "V", weights=weights)
    tb_cpu = tb.simulate(grid, n=32, seed=11, keep=True, device="cpu")
    tb_gpu = tb.simulate(grid, n=32, seed=11, keep=True, device="gpu")
    sgs = bt.SGS(vg, bt.Search(radius=100, max_samples=24)).fit(samples, "V", weights=weights)
    sgs_cpu = sgs.simulate(grid, n=32, seed=11, keep=True, device="cpu")
    sgs_gpu = sgs.simulate(grid, n=32, seed=11, keep=True, device="gpu")

    target_mean = float(np.average(v, weights=weights))
    for name, cpu_res, gpu_res in (("TurningBands", tb_cpu, tb_gpu), ("SGS", sgs_cpu, sgs_gpu)):
        rel_err = abs(gpu_res.realizations.mean() - target_mean) / target_mean
        assert rel_err < 0.15, f"{name} GPU mean err {rel_err:.3f}"
        assert abs(gpu_res.realizations.mean() - cpu_res.realizations.mean()) / target_mean < 0.05

        def mean_gamma(reals):
            gammas = []
            for r in reals[:12]:
                scores = bt.NormalScore().fit_transform(r)
                exp = bt.experimental_variogram(grid.coords, scores, 10.0, 100.0, azimuth=170)
                gammas.append(exp.gammas)
            return np.nanmean(gammas, axis=0), exp.lags

        g_cpu, lags = mean_gamma(cpu_res.realizations)
        g_gpu, _ = mean_gamma(gpu_res.realizations)
        model = vg.gamma(lags)
        mae_gpu = float(np.nanmean(np.abs(g_gpu - model)))
        mae_cpu_vs_gpu = float(np.nanmean(np.abs(g_gpu - g_cpu)))
        assert mae_gpu < 0.18, f"{name} GPU variogram MAE {mae_gpu:.3f}"
        assert mae_cpu_vs_gpu < 0.08, f"{name} GPU vs CPU variogram diff {mae_cpu_vs_gpu:.3f}"


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_snesim_gpu_channel_connectivity_and_servo():
    """Theory check: GPU SNESIM reproduces directional channel connectivity and target proportions."""
    ti = bt.datasets.channel_training_image()
    nx, ny = ti.count[:2]
    grid = bt.BlockModel((0, 0), (1, 1), (nx, ny))

    def mean_run(img, axis):
        lines = img if axis == 1 else img.T
        lengths = [len(r) for line in lines for r in "".join(map(str, line.astype(int))).split("0") if r]
        return float(np.mean(lengths)) if lengths else 0.0

    snesim = bt.SNESIM(
        ti, "facies", template_size=24, n_levels=2, target_proportions=[0.73, 0.27], servo=0.75
    )
    res = snesim.simulate(grid, n=24, seed=7, keep=True, device="gpu", mode="wave", n_paths=4)
    reals = res.realizations.reshape(-1, ny, nx)

    along = float(np.mean([mean_run(r, 0) for r in reals]))
    across = float(np.mean([mean_run(r, 1) for r in reals]))
    assert along > 1.3 * across, (
        f"expected elongated channels along Y: along={along:.1f}, across={across:.1f}"
    )
    assert abs(res.proportions[:, 1].mean() - 0.27) < 0.05


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_dss_gpu_honors_data_and_matches_cpu():
    grid = bt.BlockModel((0.0, 0.0), (4.0, 4.0), (20, 20))
    idx = np.arange(0, len(grid), 11)
    coords = grid.coords[idx]
    vals = np.exp(1.0 + 0.4 * np.sin(coords[:, 0] / 15.0))
    vg = bt.Variogram([("spherical", 0.95, 25.0)], nugget=0.05)
    search = bt.Search(radius=40.0, max_samples=16)

    dss = bt.DSS(vg, search).fit(coords, vals)
    g1 = dss.simulate(grid, n=32, seed=9, cutoffs=[2.5], keep=[0, 5], device="gpu")
    g2 = dss.simulate(grid, n=32, seed=9, cutoffs=[2.5], keep=[0, 5], device="gpu")
    cpu = dss.simulate(grid, n=32, seed=9, cutoffs=[2.5], device="cpu")
    np.testing.assert_array_equal(g1.mean, g2.mean)
    np.testing.assert_array_equal(g1.realizations, g2.realizations)
    np.testing.assert_allclose(g1.realizations[:, idx], np.tile(vals, (2, 1)), atol=1e-4)
    assert np.mean(np.abs(g1.mean - cpu.mean)) < 0.25


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_pgs_gpu_honors_data_zero_proportion_and_guards():
    grid = bt.BlockModel((0.0, 0.0), (5.0, 5.0), (20, 20))
    idx = np.arange(0, len(grid), 13)
    coords = grid.coords[idx]
    facies = (idx % 3).astype(int)
    vg = bt.Variogram([("spherical", 0.95, 30.0)], nugget=0.05)

    pgs = bt.Plurigaussian(vg, proportions=[0.35, 0.35, 0.30]).fit(coords, facies)
    a = pgs.simulate(grid, n=32, seed=12, keep=[0, 7], device="gpu")
    b = pgs.simulate(grid, n=32, seed=12, keep=[0, 7], device="gpu")
    np.testing.assert_array_equal(a.probabilities, b.probabilities)
    np.testing.assert_array_equal(a.realizations, b.realizations)
    np.testing.assert_array_equal(a.realizations[:, idx], np.tile(facies, (2, 1)))
    np.testing.assert_allclose(a.probabilities.sum(axis=1), 1.0, atol=1e-6)

    # Zero-proportion facies must never appear on GPU.
    facies_nz = np.where(facies == 0, 1, facies)
    pgs_zero = bt.Plurigaussian(vg, proportions=[0.0, 0.5, 0.5]).fit(coords, facies_nz)
    z = pgs_zero.simulate(grid, n=16, seed=3, keep=[0], device="gpu")
    assert np.all(z.realizations[0] != 0)

    # Multi-region facies cleanly rejected by device="gpu" and handled by device="auto".
    regions = [
        ([(-np.inf, 0.0), (-np.inf, 0.0)], 0),
        ([(0.0, np.inf), (0.0, np.inf)], 0),
        ([(-np.inf, 0.0), (0.0, np.inf)], 1),
        ([(0.0, np.inf), (-np.inf, 0.0)], 1),
    ]
    pgs_multi = bt.Plurigaussian([vg, vg], regions=regions).fit(coords, (idx % 2).astype(int))
    with pytest.raises(bt.InvalidInput, match="multi-region"):
        pgs_multi.simulate(grid, n=4, seed=1, device="gpu")
    auto_res = pgs_multi.simulate(grid, n=4, seed=1, device="auto")
    assert auto_res.probabilities.shape == (len(grid), 2)

    # Invalid memory raises InvalidInput even on GPU.
    with pytest.raises(bt.InvalidInput, match="memory"):
        pgs.simulate(grid, n=4, seed=1, memory=0, device="gpu")


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_multivariate_gpu_pca_maf_and_fallback():
    rng = np.random.default_rng(19)
    coords = rng.uniform(0.0, 100.0, size=(70, 3))
    coords[:, 2] = 0.0
    v0 = 2.0 + np.sin(coords[:, 0] / 20.0) + 0.4 * np.cos(coords[:, 1] / 25.0)
    v1 = 10.0 + 2.5 * v0 + 0.15 * np.sin(coords[:, 0] * 0.3)
    data = np.column_stack([v0, v1])
    grid = bt.BlockModel((0.0, 0.0), (5.0, 5.0), (20, 20))
    vg = bt.Variogram([("spherical", 0.95, 30.0)], nugget=0.05)
    sims = [bt.TurningBands(vg, bands=200), bt.TurningBands(vg, bands=200)]

    for transform in (bt.PCA(), bt.MAF(lag=25.0, tolerance=15.0)):
        mv = bt.MultivariateSimulation(transform, sims).fit(coords, data)
        a = mv.simulate(grid, n=24, seed=5, cutoffs=[2.0], keep=[0, 11], device="gpu")
        b = mv.simulate(grid, n=24, seed=5, cutoffs=[2.0], keep=[0, 11], device="gpu")
        assert len(a) == 2
        np.testing.assert_array_equal(a[0].mean, b[0].mean)
        np.testing.assert_array_equal(a[1].realizations, b[1].realizations)
        corr = float(np.corrcoef(a[0].realizations[0], a[1].realizations[0])[0, 1])
        assert corr > 0.8

    # PPMT falls back to CPU under device="auto" and raises on device="gpu".
    mv_ppmt = bt.MultivariateSimulation(bt.PPMT(), sims).fit(coords, data)
    with pytest.raises(bt.InvalidInput, match="PCA and MAF"):
        mv_ppmt.simulate(grid, n=4, seed=1, device="gpu")
    auto_res = mv_ppmt.simulate(grid, n=4, seed=1, device="auto")
    assert len(auto_res) == 2


@pytest.mark.skipif(not bt.gpu_available(), reason="no GPU compute adapter")
def test_image_quilting_gpu_honors_data_and_is_deterministic():
    channels = {"shape": "channel", "code": 1, "proportion": 0.3, "width": 5.0, "azimuth": (80, 100)}
    ti = bt.object_training_image(bt.BlockModel((0, 0), (1, 1), (48, 48)), [channels], seed=4)
    grid = bt.BlockModel((0, 0), (1, 1), (32, 32))
    rows = np.array([10, 150, 500])
    coords = grid.coords[rows]
    codes = ti["facies"][rows].astype(int)

    iq = bt.ImageQuilting(ti, "facies", patch_size=12, overlap=4, n_best=5).fit(coords, codes)
    a = iq.simulate(grid, n=8, seed=11, keep=[0, 3], device="gpu")
    b = iq.simulate(grid, n=8, seed=11, keep=[0, 3], device="gpu")
    np.testing.assert_array_equal(a.probabilities, b.probabilities)
    np.testing.assert_array_equal(a.realizations, b.realizations)
    np.testing.assert_array_equal(a.realizations[:, rows], np.tile(codes, (2, 1)))
