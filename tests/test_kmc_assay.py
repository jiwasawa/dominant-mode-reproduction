"""Tests for the KMC Fig-6 assay engine and its quantitative metrics."""
import numpy as np

from config import Config
import analysis as A
import kmc_assay as K
import kmc_report as R

SMALL = Config(k=1000, m=10)


# --------------------------- report / metrics -----------------------------
def test_boot_corr_recovers_sign_and_ci():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    y = 2.0 * x + rng.normal(scale=0.3, size=300)      # strong positive
    c = R.boot_corr(x, y, n_boot=400, seed=1)
    assert c.pearson > 0.8 and c.pearson_ci[0] > 0     # CI excludes 0
    assert c.spearman > 0.8 and c.n == 300


def test_build_basis_orients_pc1_by_growth():
    rng = np.random.default_rng(1)
    # env cloud whose true PC1 anti-correlates with growth before orientation
    growth = np.linspace(1.0, 2.0, 60)
    base = np.zeros((60, 1000))
    base[:, 0] = -growth                                # dominant direction
    base += 0.01 * rng.normal(size=base.shape)
    pca, sign = R.build_basis(base, growth)
    sc = pca.project(base)
    r = np.corrcoef(sc[:, 0], growth)[0, 1]
    assert r > 0                                        # PC1 oriented with growth


def test_curve_residual_overlap_vs_separated():
    g = np.linspace(1.0, 2.0, 80)
    env_sc = np.stack([g, 0.1 * g, np.zeros_like(g)], axis=1)
    # mutation ON the env curve at the same growths -> overlap
    on = np.stack([g, 0.1 * g, np.zeros_like(g)], axis=1)
    cr_on = R.curve_residual(env_sc, g, on, g)
    assert cr_on.verdict == "overlap"
    # mutation INVERTED (separate branch) -> separated
    inv = np.stack([-g + 3, 0.1 * g, np.zeros_like(g)], axis=1)
    cr_inv = R.curve_residual(env_sc, g, inv, g)
    assert cr_inv.verdict == "separated"
    # in-range samples on the curve, but only 40% within env growth range -> overlap-in-range
    gmix = np.concatenate([g[:32], g.max() + np.linspace(0.1, 1.0, 48)])
    mix = np.stack([np.interp(gmix, g, g), 0.1 * gmix, np.zeros_like(gmix)], axis=1)
    cr_mix = R.curve_residual(env_sc, g, mix, gmix)
    assert cr_mix.verdict == "overlap-in-range" and cr_mix.frac_in_range < 0.7


def test_sign_verdict_split_and_overlap():
    def corr(p, ci):
        return R.Corr(p, ci, p, ci, 100)
    env = corr(0.9, (0.8, 0.95))
    mut = corr(-0.95, (-0.99, -0.9))
    noi = corr(-0.9, (-0.95, -0.8))
    assert R.sign_verdict(env, mut, noi) == "split"
    pos = corr(0.8, (0.7, 0.9))
    assert R.sign_verdict(pos, pos, pos) == "overlap"


def test_pooled_pseudocount_formula():
    res = K.AssayResult(
        comp_mean=np.array([[0.5, 0.5]]),
        pooled_counts=np.array([[10.0, 0.0]]),
        pooled_total=np.array([10.0]),
        growth=np.array([1.0]), n_div_post=np.array([1]),
        n_div_total=np.array([1]), steps=1, N_max=100, dt=1.0)
    lp = res.log_comp_pooled(0.5)
    expect = np.log(np.array([[10.5 / 11.0, 0.5 / 11.0]]))
    assert np.allclose(lp, expect)


# --------------------------- engine integration ---------------------------
def test_run_condition_assay_records_and_growth():
    """One fast division per cell (warm_frac near 1) exercises the full state machine."""
    net = A.load_snapshot("runs/ode_evo/gen100.npz", "best")
    B = 8
    subs = np.broadcast_to(net["subs"], (B, SMALL.n_reactions))
    prods = np.broadcast_to(net["prods"], (B, SMALL.n_reactions))
    cats = np.broadcast_to(net["cats"], (B, SMALL.n_reactions))
    s = np.broadcast_to(np.full(SMALL.m, 1.0 / SMALL.m, np.float32), (B, SMALL.m))
    x0 = np.broadcast_to(net["x"], (B, SMALL.k))
    res = K.run_condition_assay(subs, prods, cats, s, x0, SMALL, N_max=4000,
                                target_div=1, burn_div=0, dt=1.0, chunk=50,
                                mu_ref=float(net["mu"]), warm_frac=0.9, seed=0)
    assert res.n_div_post.min() >= 1                    # every cell recorded a division
    assert np.all(res.growth > 0) and np.all(np.isfinite(res.growth))
    assert np.allclose(res.comp_mean.sum(1), 1.0, atol=1e-6)
    assert np.isfinite(res.log_comp()).all()
