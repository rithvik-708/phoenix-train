"""Durable file operations. Standard library only: the checkpoint writer process imports this."""

from __future__ import annotations

import errno
import os
from pathlib import Path

# Chaos hook (phoenix.chaos): while the file this names exists, checkpoint data writes fail
# with ENOSPC, as on a full disk. Unset outside chaos runs, where the check costs one dict
# lookup per write. A real full filesystem is tested too (tests/test_ft_diskfull.py, CI).
ENOSPC_FLAG_ENV = "PHOENIX_CHAOS_ENOSPC"


def check_disk_fault() -> None:
    flag = os.environ.get(ENOSPC_FLAG_ENV)
    if flag and os.path.exists(flag):
        raise OSError(errno.ENOSPC, "No space left on device (injected by phoenix.chaos)", flag)


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """tmp + fsync + rename + directory fsync: after a crash, `path` is old or new, never torn."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)
