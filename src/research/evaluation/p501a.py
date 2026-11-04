"""P5.0.1a artifact writers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_p501a_verdict(path: Path, verdict: dict[str, Any]) -> None:
    """Write the P5.0.1 verdict with stable LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(verdict, handle, indent=2)
        handle.write("\n")
