"""Tri-subspace Semantic Admission with Grounding Evidence."""

from .admission import TriSAGEEmbedding, safety_regularization
from .evidence import patch_evidence
from .spectral import SpectralPartition

__version__ = "0.1.0"
__all__ = ["TriSAGEEmbedding", "SpectralPartition", "patch_evidence", "safety_regularization"]
