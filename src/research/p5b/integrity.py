"""V5: SHA-256 snapshot of every frozen P2-P5A artifact, protocol and source input."""
from __future__ import annotations

import json
from pathlib import Path

from . import protocol as P

FROZEN_DIRS = ("artifacts/p2", "artifacts/p3a", "artifacts/p3b1", "artifacts/p3b2", "artifacts/p3b3",
               "artifacts/p3b4", "artifacts/p4a", "artifacts/p4b", "artifacts/p5", "artifacts/p5a")
# The registry is append-only by design; its pre-existing bytes are checked by prefix instead.
APPEND_ONLY = {"artifacts/p5/experiment_registry_v1.jsonl"}
EXTRA = ("data/research/features/features_v1.parquet", "data/research/features/features_v1_manifest.json",
         "data/research/labels/labels_v1.parquet", "requirements-research.lock.txt",
         "src/research/economics/sim.py", "src/research/economics/policies.py",
         "src/research/economics/market.py", "src/research/economics/ledger.py",
         "src/research/economics/config.py", "src/research/economics/v12.py",
         "src/research/economics/v12_r1.py", "src/research/economics/v11.py")


def snapshot() -> dict[str, str]:
    out: dict[str, str] = {}
    for directory in FROZEN_DIRS:
        for path in sorted(Path(directory).rglob("*")):
            key = str(path).replace("\\", "/")
            if path.is_file() and key not in APPEND_ONLY and "__pycache__" not in key:
                out[key] = P.sha256_file(path)
    for name in EXTRA:
        out[name] = P.sha256_file(Path(name))
    return out


def compare(before: dict[str, str], after: dict[str, str]) -> dict[str, object]:
    changed = sorted(k for k in before if after.get(k) != before[k])
    return {"files_checked": len(before), "changed": changed, "added": sorted(set(after) - set(before)),
            "unchanged": not changed}


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1])
    target.write_bytes((json.dumps(snapshot(), sort_keys=True, indent=0) + "\n").encode("utf-8"))
    print(len(json.loads(target.read_text("utf-8"))))
