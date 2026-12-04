"""Deprecated: Spanish name of `eho.bayes_memory` (up to v0.10.4). Kept so old code and checkpoints still work."""
from eho._compat import forward_module as _forward

_forward(__name__, "eho.bayes_memory", globals())
