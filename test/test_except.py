#!/usr/bin/env python

from pytest import raises
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def test_unpacker_resumes_cleanly_after_hook_exception():
    def hook(obj):
        if b"buzz" in obj:
            raise DummyException
        return obj

    up = Unpacker(object_hook=hook, raw=True)
    up.feed(packb({"fizz": {"buzz": "spam"}}))
    with raises(DummyException):
        up.unpack()
    # Resuming from the half-built nested map would reuse its (already
    # released) key and corrupt the stream.
    up.feed(packb({"ok": 1}))
    assert list(up)[-1] == {b"ok": 1}


def test_hook_exception_keeps_consumed_map_key_alive():
    captured = []

    def hook(obj):
        captured.append(obj)
        raise DummyException

    key = b"k" * 64
    with raises(DummyException):
        unpackb(packb({key: b"v"}, use_bin_type=True), object_hook=hook)
    # Recycle freed memory so a key released twice would be overwritten.
    junk = [bytes([i % 256]) * 64 for i in range(1000)]
    assert list(captured[0]) == [key]
    del junk


def test_unpacker_skip_error_does_not_release_stale_objects():
    up = Unpacker()
    up.feed(packb([[[0]]]))
    obj = up.unpack()
    del obj
    # Reuse the memory of the freed lists, so a stale pointer left in the
    # parser stack by the previous unpack() now refers to these live objects.
    fillers = [[] for _ in range(100)]
    extra_refs = list(fillers)
    before = [sys.getrefcount(f) for f in fillers]
    up.feed(b"\x91\x91\x91\xc1")  # nested fixarray(1) x3 + undefined tag
    with raises(FormatError):
        up.skip()
    assert [sys.getrefcount(f) for f in fillers] == before
    del extra_refs
