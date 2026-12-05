"""v0.12.1: Bayesian sentinel scores (scalars, fields, latent, all)."""
import pytest
import torch

from eho import Twin
from eho.bayes_system import BayesSentinel, SENTINEL_SCORES
from eho.domains import concat

CFG = {"name": "t", "domain": {"name": "glucose", "regimes": ["healthy", "t2d"], "episodes_per_regime": 12,
                               "samples_per_episode": 6, "validation_episodes": 4, "calibration_episodes": 10},
       "colony": {"n_agents": 2}, "training": {"epochs": 2, "device": "cpu"}}


@pytest.fixture(scope="module")
def setup():
    g = Twin.from_config(CFG).train(verbose=False)
    g.fit_bayesian_memory(r=4, steps=50)
    d0 = g.domain_variant(0)
    calib = concat(*[d0.generate(1, 6, ["healthy", "t2d"][i % 2], 77_000 + i) for i in range(30)])
    test = concat(*[d0.generate(1, 6, "insulin_deficient", 78_000 + i) for i in range(6)])
    return g, calib, test


def test_every_score_gives_valid_pvalues_and_default_is_unchanged(setup):
    g, calib, test = setup
    mb = g._mb()
    for score in SENTINEL_SCORES:
        s = BayesSentinel(2, 0.1, score=score).fit(mb, g.agents, calib, seed=0)
        p, eps = s.pvalues(mb, g.agents, test, seed=0)
        assert eps.numel() == 6 and ((p > 0) & (p <= 1)).all()
        assert ("score" in s.description()) == (score != "scalars")      # default description as in v0.12.0
        r = BayesSentinel.from_state(s.to_state())
        assert r.score == score and torch.equal(r.pvalues(mb, g.agents, test, seed=0)[0], p)


def test_latent_score_and_all_is_a_bonferroni_of_residuals_and_latent(setup):
    g, calib, test = setup
    mb = g._mb()
    z = {sc: BayesSentinel(2, 0.1, score=sc).scores(mb, g.agents, test, seed=0)[0]
         for sc in ("scalars+fields", "latent", "all")}
    assert (z["latent"] >= 0).all() and torch.isfinite(z["latent"]).all()
    assert z["all"].shape == (6, 2)
    assert torch.allclose(z["all"][:, 0], z["scalars+fields"]) and torch.allclose(z["all"][:, 1], z["latent"])
    s = {sc: BayesSentinel(2, 0.1, score=sc).fit(mb, g.agents, calib, seed=0) for sc in ("scalars+fields", "latent", "all")}
    p = {sc: s[sc].pvalues(mb, g.agents, test, seed=0)[0] for sc in s}
    assert torch.allclose(p["all"], (2 * torch.minimum(p["scalars+fields"], p["latent"])).clamp(max=1.0))


def test_bad_score_and_latent_without_context_fail(setup):
    g, calib, _ = setup
    with pytest.raises(ValueError, match="unknown sentinel score"):
        BayesSentinel(2, 0.1, score="nope")
    with pytest.raises(ValueError, match="k >= 1"):
        BayesSentinel(0, 0.1, score="latent").fit(g._mb(), g.agents, calib)


def test_twin_exposes_the_score_and_it_survives_a_safe_save(setup, tmp_path):
    g, calib, test = setup
    g.calibrate_bayes_sentinel(calib=calib, k=2, alpha=0.1, score="all")
    assert g.bayes_sentinel.score == "all"
    before = g.monitor_bayes(test)["p_value"]
    g.save(tmp_path / "m.eho", mode="deployment")
    h = Twin.load(tmp_path / "m.eho")
    assert h.bayes_sentinel.score == "all"
    assert torch.allclose(h.monitor_bayes(test)["p_value"], before, equal_nan=True)
