"""v0.12.3 audit fixes: NaN calibration scores of the context sentinel, double-precision acceptance,
non-negative failure index, provenance with untracked sources."""
import math

import pytest
import torch

from eho.bayes_system import BayesCertificate, ContextSentinel


def test_context_sentinel_drops_nan_scores(monkeypatch):
    import eho.bayes_system as bs
    scores = iter([0.5, 1.0, 2.0, float("nan")] + [1.5] * 20)
    monkeypatch.setattr(bs, "features", lambda mb, agents, calib: None)
    monkeypatch.setattr(bs, "context_surprise", lambda *a, **k: next(scores))
    monkeypatch.setattr(bs, "_split", lambda calib, k, seed: [(None, None)] * 24)
    monkeypatch.setattr(bs, "system_fingerprint", lambda *a, **k: "x")
    s = ContextSentinel(k=2, alpha=0.1).fit(None, [], {"scalars": torch.zeros(24, 2)})
    assert s.n_dropped == 1 and s.cal.numel() == 23
    assert bool(torch.isfinite(s.cal).all())
    # p-value of a score above every calibration score: 1/(n+1) with n counting only finite scores
    assert math.isclose(s.pvalue(10.0), 1 / 24)
    assert s.pvalue(float("nan")) != s.pvalue(float("nan"))        # NaN at deployment -> NaN p -> alarm


def test_failure_index_must_be_non_negative():
    with pytest.raises(ValueError):
        BayesCertificate(k=2, risk=0.1, delta=0.1, tolerance=1.0, fail_scale=[1.0], failure=-1)
