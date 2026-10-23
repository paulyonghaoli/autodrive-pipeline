"""Content-addressed dataset versions.

A dataset version is a hash of everything that determines the bytes of the output:
source data, the code that transforms it, upstream contracts it consumes, and config.
Same inputs → same version (a re-run is a no-op); any input change → a new version
directory, never an in-place overwrite.

What is deliberately *not* in the hash: the git commit SHA and timestamps. They're
recorded as provenance in the manifest, but hashing the commit would mint a new dataset
version for every unrelated commit (a README edit), and a dirty working tree would be
invisible. Hashing file contents gets both cases right.
"""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

VERSION_LENGTH = 12  # hex chars shown in paths; the manifest keeps the full digest


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fingerprint_files(paths: Iterable[Path], root: Path) -> str:
    """Hash of file names (relative to root) and contents, independent of listing order."""
    h = hashlib.sha256()
    for p in sorted(Path(p) for p in paths):
        h.update(str(p.relative_to(root)).encode())
        h.update(b"\0")
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def canonical_json(obj) -> bytes:
    """Stable serialization: sorted keys, no whitespace variance."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def version_of(inputs: dict) -> str:
    """Full sha256 of the canonical inputs; use [:VERSION_LENGTH] for directory names."""
    return sha256_bytes(canonical_json(inputs))
