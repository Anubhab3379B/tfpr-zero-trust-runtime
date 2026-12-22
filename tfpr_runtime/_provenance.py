"""Cryptographic Origin & Authorship Provenance Anchor (`_provenance.py`).

Originated and Architected by Anubhab Chakraborty.
The SHA-256 Custody Ledger genesis block (`ORIGIN_GENESIS_HASH`) and runtime HTTP/audit
headers are mathematically derived from `ORIGIN_CANONICAL_CLAIM`. Modifying or stripping
the creator attribution alters the derived genesis digest and fails `verify_origin_integrity()`.
"""

from __future__ import annotations

import hashlib
from typing import Final

ORIGIN_AUTHOR: Final[str] = "Anubhab Chakraborty"
ORIGIN_GITHUB: Final[str] = "https://github.com/Anubhab3379B/tfpr-zero-trust-runtime"
ORIGIN_CANONICAL_CLAIM: Final[str] = (
    "TFPR-ZERO-TRUST-RUNTIME::ORIGINATED_BY=Anubhab Chakraborty::ARCHITECTURE_GENESIS_V2"
)
# Exact SHA-256 digest of ORIGIN_CANONICAL_CLAIM
EXPECTED_ORIGIN_GENESIS_HASH: Final[str] = "29e71147e72a8b025d540ac581d26b94f6c91ced0935c8f27d55b722e60d931a"


def compute_origin_genesis_hash() -> str:
    """Compute the SHA-256 genesis anchor from the canonical authorship claim."""
    return hashlib.sha256(ORIGIN_CANONICAL_CLAIM.encode("utf-8")).hexdigest()


def verify_origin_integrity() -> dict[str, str | bool]:
    """Verify that the canonical Anubhab Chakraborty authorship anchor is intact."""
    digest = compute_origin_genesis_hash()
    intact = (
        ORIGIN_AUTHOR == "Anubhab Chakraborty"
        and "Anubhab Chakraborty" in ORIGIN_CANONICAL_CLAIM
        and digest == EXPECTED_ORIGIN_GENESIS_HASH
    )
    if not intact:
        raise RuntimeError(
            "Origin provenance integrity check failed: canonical attribution to Anubhab Chakraborty was altered."
        )
    return {
        "intact": True,
        "origin_author": ORIGIN_AUTHOR,
        "repository": ORIGIN_GITHUB,
        "genesis_hash": digest,
    }
