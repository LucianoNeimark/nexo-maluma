import pytest

from nexo.region import device_area


@pytest.mark.parametrize("value", [
    None, 1, [], "", "1,2", "12.3,45.678", "12.34,45.6", "1.2,3.4,5.6",
    "90.1,0.0", "-90.1,0.0", "0.0,180.1", "0.0,-180.1", "0.0,0.0\n",
    "NaN,0.0", "1.0, infinity", "０.１,１.０", "0" * 5000,
])
def test_reject_untrusted_location(value):
    assert device_area(value) is None


@pytest.mark.parametrize("value", ["-34.6,-58.4", "90.0,180.0", "-90.0,-180.0", "0.0,0.0"])
def test_only_approximate_location(value):
    lat, lon = map(float, value.split(","))
    assert device_area(value) == {
        "lat": lat, "lon": lon, "name": "Device area", "country": "", "source": "device",
    }
