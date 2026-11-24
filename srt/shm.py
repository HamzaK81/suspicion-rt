"""POSIX shared-memory segments (they live in /dev/shm on Linux).

The runtime manages segment lifetime itself: the supervisor creates every
segment and unlinks it on exit, child processes only attach. Python's
resource_tracker is bypassed on purpose, so a child that exits (or is killed)
never unlinks a segment other processes are still using.
"""
import os
import sys
from multiprocessing import resource_tracker, shared_memory

_NEW_API = sys.version_info >= (3, 13)


def _open(name, create, size):
    if _NEW_API:
        return shared_memory.SharedMemory(name=name, create=create, size=size, track=False)
    # Python <= 3.12 always registers the segment with the resource tracker. Many
    # processes attaching the same segment at once then race on register/unregister,
    # so skip registration entirely while opening.
    original = resource_tracker.register
    resource_tracker.register = lambda *a, **k: None
    try:
        return shared_memory.SharedMemory(name=name, create=create, size=size)
    finally:
        resource_tracker.register = original


def create(name, size):
    unlink(name)
    return _open(name, True, size)


def attach(name):
    return _open(name, False, 0)


def unlink(name):
    try:
        os.unlink(f"/dev/shm/{name}")
    except FileNotFoundError:
        pass
