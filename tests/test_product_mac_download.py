import json

import pytest

from examples.product.cloud.mac_release import download


def test_versioned_public_release():
    sha = "81" * 32
    rule, details = download(json.dumps({"sha256": sha, "bytes": 363_054_101}))
    assert rule == {"source": "/descargar/mac", "permanent": False,
                    "destination": f"https://ixccvxumgquincpt.public.blob.vercel-storage.com/mac/{sha}/Nexo-Mac.zip?download=1"}
    assert sha in details and "363 MB" in details and "shasum -a 256" in details


@pytest.mark.parametrize("override", [
    {"bytes": True}, {"bytes": -1}, {"bytes": 0}, {"bytes": 10**12}, {"bytes": "4"},
    {"sha256": "../redirect"}, {"sha256": "f"*63}, {"sha256": None},
    {"sha256": "a"*63 + " "}, {"url": "https://example.org/"}, {"key": "test"},
])
def test_reject_other_origins_credentials_and_invalid_metadata(override):
    with pytest.raises(ValueError):
        download(json.dumps({**{"bytes": 350000000, "sha256": "b"*64}, **override}))
