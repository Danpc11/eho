"""v0.12.2: theory review. Observation model without double counting, expected gain Δ(x*, C), certified event."""
import torch

from eho.bayes_memory import BayesianFieldMemory
from eho.bayes_system import BayesCertificate


def _mb(seed=0, D=2, F=1, r=4):
    torch.manual_seed(seed)
    mb = BayesianFieldMemory(d_feat=6, n_out=D, d_tok=5, n_fields=F, r=r)
    with torch.no_grad():
        mb.logit_temp.fill_(0.0)
    return mb.eval()


def _ctx(mb, k=2, N=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    feats, tok = torch.randn(k, 6, generator=g), torch.randn(k, N, 5, generator=g)
    Jc, Jfc = mb.J(feats), mb.Jf(tok)
    return Jc.detach(), torch.randn(k, mb.n_out, generator=g), Jfc.detach(), torch.randn(k, N, mb.n_fields, generator=g)


def test_curve_then_its_own_summary_adds_no_information():
    """The decisive test: a curve, and then the 2-h value read off that same curve, must leave the same
    uncertainty. Under the preregistered 'independent' model it does not (double counting)."""
    mb = _mb()
    Jc, ec, Jfc, efc = _ctx(mb)
    with torch.no_grad():                                          # the curve alone, written out
        w = mb.temp / mb.Rf
        S_curve = torch.linalg.inv(torch.eye(mb.r) + torch.einsum("knfr,f,knfs->rs", Jfc, w, Jfc))
    _, S_both = mb.posterior_fields(Jc, ec, Jfc, efc, observation="curve")
    assert torch.allclose(S_curve, S_both, atol=1e-6)
    _, S_ind = mb.posterior_fields(Jc, ec, Jfc, efc, observation="independent")
    assert torch.trace(S_ind) < torch.trace(S_both) - 1e-4        # the old model counts it twice


def test_a_separate_measurement_does_reduce_uncertainty():
    mb = _mb()
    Jc, ec, Jfc, efc = _ctx(mb, k=3)
    rows = torch.tensor([False, False, True])                     # third row: a separate 2-h reading, no curve
    _, S2 = mb.posterior_fields(Jc[:2], ec[:2], Jfc[:2], efc[:2], observation="curve")
    _, S3 = mb.posterior_fields(Jc, ec, Jfc, efc, observation="curve", scalar_rows=rows)
    ev = torch.linalg.eigvalsh(S2 - S3)
    assert ev.min() > -1e-6 and torch.trace(S2 - S3) > 1e-4      # Σ3 ⪯ Σ2, strictly smaller


def test_expected_gain_matches_monte_carlo():
    """Δ = tr[J*(I − Σ_C)J*ᵀ] = E‖e*‖² − E‖e* − J* m_C‖² under the model (known parameters)."""
    mb = _mb(seed=3)
    Jc, _, Jfc, _ = _ctx(mb, k=2, seed=4)
    Jq = mb.J(torch.randn(1, 6, generator=torch.Generator().manual_seed(5))).detach()
    g = torch.Generator().manual_seed(6)
    n = 40000
    z = torch.randn(n, mb.r, generator=g)
    R, Rf = mb.R.detach(), mb.Rf.detach()
    ec = torch.einsum("kdr,nr->nkd", Jc, z) + torch.randn(n, *Jc.shape[:2], generator=g) * R.sqrt()
    efc = torch.einsum("kmfr,nr->nkmf", Jfc, z) + torch.randn(n, *Jfc.shape[:3], generator=g) * Rf.sqrt()
    eq = torch.einsum("dr,nr->nd", Jq[0], z) + torch.randn(n, mb.n_out, generator=g) * R.sqrt()
    with torch.no_grad():
        mb.logit_temp.fill_(30.0)                                  # τ = 1: the exact likelihood
        S = mb.posterior_fields(Jc, ec[0], Jfc, efc[0])[1]
        m = torch.stack([mb.posterior_fields(Jc, ec[i], Jfc, efc[i])[0] for i in range(2000)])
        gain_mc = (eq[:2000] ** 2).sum(-1) - ((eq[:2000] - m @ Jq[0].T) ** 2).sum(-1)
        gain = mb.expected_gain(Jq, S)
    se = gain_mc.std() / 2000 ** 0.5
    assert abs(float(gain_mc.mean() - gain[0])) < 4 * float(se) + 1e-3


def test_failure_events_differ():
    e = torch.tensor([[1.8, 0.0], [0.5, 0.5], [0.9, 1.2]])       # errors already divided by the tolerances
    y = torch.zeros(3, 2)
    mean = BayesCertificate(2, fail_scale=[1.0, 1.0]).fails(e, y)
    mx = BayesCertificate(2, fail_scale=[1.0, 1.0], failure="max").fails(e, y)
    g2h = BayesCertificate(2, fail_scale=[1.0, 1.0], failure=0).fails(e, y)
    assert mean.tolist() == [False, False, True]                   # 1.8 and 0 average 0.9: a "success"
    assert mx.tolist() == [True, False, True]
    assert g2h.tolist() == [True, False, False]


def test_failure_rule_roundtrip_and_fingerprint_unchanged_for_mean():
    c = BayesCertificate(2, fail_scale=[1.0, 2.0], failure="max")
    assert BayesCertificate.from_state(c.to_state()).failure == "max"
    assert "failure" not in BayesCertificate(2, fail_scale=[1.0, 2.0]).description()
    try:
        BayesCertificate(2, fail_scale=[1.0], failure="median")
        assert False
    except ValueError:
        pass
