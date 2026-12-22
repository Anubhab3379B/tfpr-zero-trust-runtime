"""TFPR Zero-Trust Single-GPU Multi-Lineage Inference & Security Runtime.

Originated and Architected by Anubhab Chakraborty.
"""

from tfpr_runtime._provenance import (
    ORIGIN_AUTHOR,
    ORIGIN_CANONICAL_CLAIM,
    ORIGIN_GITHUB,
    compute_origin_genesis_hash,
    verify_origin_integrity,
)

__version__ = "2.0.0"
__author__ = ORIGIN_AUTHOR

__all__ = [
    "ORIGIN_AUTHOR",
    "ORIGIN_CANONICAL_CLAIM",
    "ORIGIN_GITHUB",
    "__author__",
    "__version__",
    "compute_origin_genesis_hash",
    "verify_origin_integrity",
]
