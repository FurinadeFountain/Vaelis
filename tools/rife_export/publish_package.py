"""Publish a complete generated package on macOS; old data stays in the staging directory."""
import ctypes
import errno
import os
import sys
from pathlib import Path


def publish(staged: Path, destination: Path):
    try:
        staged.rename(destination)
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        # rename(2) cannot replace a nonempty directory. Exchange the two
        # directories atomically on the same volume, without a reader gap.
        libc = ctypes.CDLL(None, use_errno=True)
        rename_swap = 0x00000002  # <sys/stdio.h>, RENAME_SWAP
        if libc.renamex_np(os.fsencode(staged), os.fsencode(destination), rename_swap) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(destination))


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]))
