"""Timestamps that say which clock they came from. Two stamps are comparable only when their
``clock_domain`` is equal: the host name plus the boot id, so a reboot starts a new domain."""

import os
import re
import socket
import subprocess
import time
from functools import cache


@cache
def _boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        pass
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, check=True
        ).stdout
        found = re.search(r"sec\s*=\s*(\d+)", out)
        if found:
            return found.group(1)
    except (OSError, subprocess.CalledProcessError):
        pass
    return "unknown"


@cache
def _host() -> str:
    return socket.gethostname()


def now() -> dict:
    """The monotonic and wall time now, with the host, process and clock domain."""
    host = _host()
    return {
        "t_mono_ns": time.monotonic_ns(),
        "t_wall": time.time(),
        "clock_domain": f"{host}/{_boot_id()}",
        "host": host,
        "pid": os.getpid(),
    }
