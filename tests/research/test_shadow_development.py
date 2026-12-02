import hashlib
import json

import pytest

from scripts.research import shadow_development as dev


@pytest.mark.parametrize("registered_matches", [False, True])
def test_archive_requires_registered_and_official_checksums(
    tmp_path, monkeypatch, registered_matches
):
    cache = tmp_path / "read-only-cache"
    cache.mkdir()
    reference = tmp_path / "reference.json"
    key = "TAO:2024-06"
    name = "TAOUSDT-1h-2024-06.zip"
    body = b"fake archive"
    digest = hashlib.sha256(body).hexdigest()
    reference.write_text(
        json.dumps(
            {
                "provenance": {
                    "sha256": {
                        key: digest if registered_matches else "f" * 64,
                    }
                }
            }
        )
    )
    (cache / name).write_bytes(body)
    (cache / f"{name}.CHECKSUM").write_text(f"{'0' * 64}    {name}\n")
    monkeypatch.setattr(dev, "REFERENCE", reference)
    monkeypatch.setattr(dev, "SYMBOLS", ("TAO",))
    monkeypatch.setattr(dev, "MONTHS", ("2024-06",))
    expected = "checksum" if registered_matches else "registered hash"
    with pytest.raises(ValueError, match=expected):
        dev.verified_market(cache)
    assert (cache / name).read_bytes() == body
