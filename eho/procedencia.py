"""Deprecated: Spanish name of `eho.provenance` (up to v0.10.4). Kept so old code and checkpoints still work."""
from eho._compat import forward_module as _forward

_forward(__name__, "eho.provenance", globals())
