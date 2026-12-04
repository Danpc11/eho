"""Deprecated: Spanish name of `eho.foraging` (up to v0.10.4). Kept so old code and checkpoints still work."""
from eho._compat import forward_module as _forward

_forward(__name__, "eho.foraging", globals())
