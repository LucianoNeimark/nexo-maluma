"""Offline location lookup with a small fixture in the system zone.tab format."""
import pytest

from nexo import node_location as location


@pytest.fixture(autouse=True)
def table(tmp_path, monkeypatch):
    root = tmp_path / "zoneinfo"
    root.mkdir()
    (root / "zone.tab").write_text(
        "# ISO 3166 coordinates zone\n"
        "AR\t-3436-05827\tAmerica/Argentina/Buenos_Aires\tBuenos Aires (BA, CF)\n"
        "ES\t+4024-00341\tEurope/Madrid\tSpain (mainland)\n"
        "JP\t+353916+1394441\tAsia/Tokyo\n"
        "US\t+404251-0740023\tAmerica/New_York\n"
    )
    (root / "tzdata.zi").write_text("L America/New_York US/Eastern\nL America/New_York EST\n")
    monkeypatch.setattr(location, "_ROOTS", (tmp_path / "missing", root))
    monkeypatch.setattr(location, "_LOCALTIME", tmp_path / "localtime")
    monkeypatch.setattr(location, "_TIMEZONE", tmp_path / "timezone")
    monkeypatch.delenv("TZ", raising=False)
    location._zones.cache_clear()
    yield root
    location._zones.cache_clear()


@pytest.mark.parametrize("zone,name,country,lat,lon", [
    ("America/Argentina/Buenos_Aires", "Buenos Aires", "AR", -34.60, -58.45),
    ("America/Buenos_Aires", "Buenos Aires", "AR", -34.60, -58.45),
    ("Europe/Madrid", "Madrid", "ES", 40.40, -3.68),
    ("Asia/Tokyo", "Tokyo", "JP", 35.65, 139.74),
    ("US/Eastern", "New York", "US", 40.71, -74.01),
])
def test_reference_cities(zone, name, country, lat, lon):
    assert location.zone_location(zone) == {
        "name": name, "country": country, "lat": lat, "lon": lon, "source": "timezone",
    }


@pytest.mark.parametrize("value", [
    None, 1, [], "", "UTC", "Etc/UTC", "Etc/GMT+3", "EST", "+03:00", "Unknown/City",
    "../etc/passwd", "/etc/localtime", "/usr/share/zoneinfo/Europe/Madrid",
    "Asia/../Asia/Tokyo", "Asia/Tokyo\x00", "Asia/Tokyo\n", "A/" + "x" * 5000,
])
def test_only_named_geographic_zones(value):
    assert location.zone_location(value) is None


def test_explicit_zone_takes_precedence(table, monkeypatch):
    location._LOCALTIME.symlink_to(table / "Asia/Tokyo")
    assert location.detect_zone() == "Asia/Tokyo"
    monkeypatch.setenv("TZ", ":America/Buenos_Aires")
    assert location.detect_zone() == "America/Argentina/Buenos_Aires"
    monkeypatch.setenv("TZ", f":{table}/Europe/Madrid")
    assert location.detect_zone() == "Europe/Madrid"
    for value in ("UTC", "", "Etc/GMT+8", "../../etc/passwd"):
        monkeypatch.setenv("TZ", value)
        assert location.detect_zone() is None


@pytest.mark.parametrize("link", [
    "../usr/share/zoneinfo/Europe/Madrid", "/var/db/timezone/tz/2026f/zoneinfo/Europe/Madrid",
])
def test_system_paths(link):
    location._LOCALTIME.symlink_to(link)
    assert location.detect_zone() == "Europe/Madrid"


def test_timezone_text_and_missing_table(table):
    assert location.detect_zone() is None
    location._TIMEZONE.write_text("Asia/Tokyo\n")
    assert location.detect_zone() == "Asia/Tokyo"
    (table / "zone.tab").unlink()
    location._zones.cache_clear()
    assert location.detect_zone() is None
    assert location.zone_location("Asia/Tokyo") is None
