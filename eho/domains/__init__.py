"""Pluggable EHO domains. For a new one: `python -m eho new-domain <name>`."""
from .base import episode_hashes, assert_disjoint
from .base import (Domain, concat, subset, split_episodes, register_domain, create_domain,
                   available_domains, REGISTRY)
from .blood import Blood
from .advdiff1d import AdvectionDiffusion1D
from .burgers1d import Burgers1D
from .pdebench import PDEBench1D
from .from_file import DomainFile
from .glucose import Glucose

__all__ = ["Domain", "Blood", "Glucose", "AdvectionDiffusion1D", "Burgers1D", "PDEBench1D", "DomainFile", "concat", "subset", "split_episodes",
           "register_domain", "create_domain", "available_domains", "REGISTRY"]
