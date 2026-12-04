"""Deprecated: Spanish name of `eho.domains.advdiff1d` (up to v0.10.4). Kept so old code and checkpoints still work."""
from eho._compat import forward_module as _forward

_forward(__name__, "eho.domains.advdiff1d", globals())
