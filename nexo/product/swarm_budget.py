"""Read-only, local Qwen 14B resource advertisement. All capacities round down."""
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from nexo.pipeline import large

_MIB = 1 << 20
# Only a successful in-process hash can populate this cache. Never serialize it.
_verified = {}


def _query(*cmd):
    return subprocess.check_output(cmd, timeout=5, text=True, stderr=subprocess.DEVNULL,
                                   env={"LC_ALL": "C"})


def _limits():
    import mlx.core as mx

    info = mx.device_info()
    return info["memory_size"], info["max_recommended_working_set_size"], mx.get_memory_limit()


def _available():
    """Match the frozen worker's device ceiling and stream loader's memory check."""
    try:
        limits = _limits()
        pressure = int(_query("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
        if pressure != 1:
            print("Presión de memoria elevada. Se ofrecen 0 MiB.", file=sys.stderr)
            return 0
        stats = _query("/usr/bin/vm_stat")
        pages = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", stats, re.M)}
        # Compressed pages and swap cannot be offered as available unified memory.
        size = os.sysconf("SC_PAGE_SIZE")
        if size <= 0 or any(type(n) is not int or n <= 0 for n in limits):
            raise ValueError
        available = (pages["Pages free"] + pages["File-backed pages"]) * size
        return min(available, *limits) // _MIB
    except (AttributeError, ImportError, OSError, subprocess.SubprocessError, KeyError,
            TypeError, ValueError, RuntimeError, MemoryError):
        print("No se pudo verificar la memoria disponible. Se ofrecen 0 MiB.", file=sys.stderr)
        return 0


def _signature(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _verified_shard(folder, name, expected):
    """Pin the file descriptor and reject links, replacements and mid-read writes."""
    def status():
        return os.stat(name, dir_fd=folder, follow_symlinks=False)

    try:
        before = status()
        if not stat.S_ISREG(before.st_mode):
            return False
        signature = _signature(before)
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        with os.fdopen(fd, "rb") as stream:
            if _signature(os.fstat(fd)) != signature:
                return False
            if (_verified.get(expected) != signature
                    and hashlib.file_digest(stream, "sha256").hexdigest() != expected):
                return False
            if _signature(os.fstat(fd)) != signature or _signature(status()) != signature:
                return False
        _verified[expected] = signature
        return True
    except OSError:
        return False


def _storage(root):
    # Missing cache directories need no creation to measure the target volume.
    volume = root
    try:
        while True:
            try:
                if not stat.S_ISDIR(volume.lstat().st_mode):
                    raise OSError
                break
            except FileNotFoundError:
                if volume == volume.parent:
                    raise
                volume = volume.parent
        cached = []
        if root == volume:
            folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for name, digest in sorted(large.SHARDS.items()):
                    if _verified_shard(folder, name, digest):
                        cached.append(int(name.split("-")[1]))
            finally:
                os.close(folder)
        return max(0, shutil.disk_usage(volume).free // _MIB), cached
    except OSError:
        print("No se pudo verificar el almacenamiento. Se ofrecen 0 MiB.", file=sys.stderr)
        return 0, []


def budget(root: Path, *, ram_mib: int | None = None, disk_mib: int | None = None) -> dict:
    """Overrides are voluntary upper bounds, never substitutes for measurements."""
    for cap in (ram_mib, disk_mib):
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("Expected a nonnegative MiB limit")
    disk, cached = _storage(Path(root))
    ram = _available()
    return dict(ram_mib=ram if ram_mib is None else min(ram, ram_mib),
                disk_mib=disk if disk_mib is None else min(disk, disk_mib), cached=cached)


def _ids(values):
    if (type(values) is not list or len(values) > 8
            or any(type(v) is not int or not 1 <= v <= 8 for v in values)
            or len(values) != len(set(values))):
        raise ValueError("Invalid shard set")
    return set(values)


def fits(profile, stage):
    """Recheck a selected stage. Losing a pinned shard requires a new plan."""
    from .swarm_capacity import disk_mib

    if not isinstance(profile, dict) or not isinstance(stage, dict):
        return False
    try:
        ram, disk = profile["ram_mib"], profile["disk_mib"]
        if any(type(n) is not int or n < 0 for n in (ram, disk, stage["ram_mib"], stage["disk_mib"])):
            return False
        needed, allowed = _ids(stage["shards"]), _ids(stage["download"])
        missing = needed - _ids(profile["cached"])
        if not needed or not missing <= allowed <= needed or not 0 < stage["ram_mib"] <= ram:
            return False
        sizes = stage["shard_bytes"]
        if (not isinstance(sizes, dict) or sizes.keys() != {str(i) for i in needed}
                or any(type(n) is not int or n <= 0 for n in sizes.values())):
            return False
        return stage["disk_mib"] == disk_mib(sizes, allowed) and disk >= disk_mib(sizes, missing)
    except (KeyError, TypeError, ValueError):
        return False
