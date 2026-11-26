"""Zero-copy mmap constraint lexicon (no N-gram statistical model).

Reads `data/lexicon/lexicon.bin` via OS read-only `mmap` and binary search,
keeping process dirty memory footprint near zero (< 8 MB RSS).
"""

from __future__ import annotations

import bisect
import mmap
import struct
from pathlib import Path

MAGIC_V1 = b"NIMELEX1"
MAGIC_V2 = b"NIMELEX2"


class _MMapSortedTable:
    def __init__(self, mm: mmap.mmap, offset: int, length: int, version: int = 1) -> None:
        self.mm = mm
        self.base = offset
        self.version = version
        self.count = struct.unpack_from("<I", mm, offset)[0]
        self.offsets_start = offset + 4
        self.data_start = self.offsets_start + (self.count + 1) * 4
        self._length = length

    def _rec_bounds(self, idx: int) -> tuple[int, int]:
        s, e = struct.unpack_from("<2I", self.mm, self.offsets_start + idx * 4)
        return self.data_start + s, self.data_start + e

    def _key_at(self, idx: int) -> bytes:
        s, e = self._rec_bounds(idx)
        rec = self.mm[s:e]
        sep = rec.find(b"\x00")
        return rec[:sep]

    def _raw_val_at(self, idx: int) -> list[str]:
        s, e = self._rec_bounds(idx)
        rec = self.mm[s:e]
        sep = rec.find(b"\x00")
        return rec[sep + 1 :].decode("utf-8").split("\t")

    def _lower_bound(self, target: bytes) -> int:
        lo, hi = 0, self.count
        while lo < hi:
            mid = (lo + hi) >> 1
            if self._key_at(mid) < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def get(self, key: str) -> list[str]:
        kb = key.encode("utf-8")
        idx = self._lower_bound(kb)
        if idx < self.count and self._key_at(idx) == kb:
            toks = self._raw_val_at(idx)
            if self.version == 2:
                return [t[1:] for t in toks if len(t) > 1]
            return toks
        return []

    def get_tiered(self, key: str) -> list[tuple[str, int]]:
        kb = key.encode("utf-8")
        idx = self._lower_bound(kb)
        if idx < self.count and self._key_at(idx) == kb:
            toks = self._raw_val_at(idx)
            if self.version == 2:
                return [(t[1:], ord(t[0]) - 48) for t in toks if len(t) > 1]
            return [(t, 0) for t in toks]
        return []

    def has_prefix(self, key: str) -> bool:
        kb = key.encode("utf-8")
        idx = self._lower_bound(kb)
        if idx < self.count:
            k = self._key_at(idx)
            if k == kb or k.startswith(kb + b" "):
                return True
        kb_sp = kb + b" "
        idx2 = self._lower_bound(kb_sp)
        return idx2 < self.count and self._key_at(idx2).startswith(kb_sp)


class ConstraintTrie:
    """Read-only mmap Pinyin-to-Hanzi constraint lexicon."""

    def __init__(self, bin_path: str | Path) -> None:
        self.path = Path(bin_path)
        self._fh = self.path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic = self._mm[:8]
        if magic == MAGIC_V2:
            self.version = 2
        elif magic == MAGIC_V1:
            self.version = 1
        else:
            raise ValueError(f"Invalid lexicon magic in {self.path}")
        t1_off, t1_len, t2_off, t2_len = struct.unpack_from("<4Q", self._mm, 8)
        self._exact = _MMapSortedTable(self._mm, t1_off, t1_len, version=self.version)
        self._jianpin = _MMapSortedTable(self._mm, t2_off, t2_len, version=self.version)

    @classmethod
    def from_mmap(cls, path: str | Path) -> ConstraintTrie:
        return cls(path)

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def lookup_exact(self, syllables: tuple[str, ...]) -> list[str]:
        return self._exact.get(" ".join(syllables))

    def lookup_exact_tiered(self, syllables: tuple[str, ...]) -> list[tuple[str, int]]:
        return self._exact.get_tiered(" ".join(syllables))

    def has_prefix(self, syllables: tuple[str, ...]) -> bool:
        return self._exact.has_prefix(" ".join(syllables))

    def lookup_jianpin(self, initials: tuple[str, ...]) -> list[str]:
        return self._jianpin.get(" ".join(initials))

    def lookup_jianpin_tiered(self, initials: tuple[str, ...]) -> list[tuple[str, int]]:
        return self._jianpin.get_tiered(" ".join(initials))

    def lookup_single_char(self, syl: str) -> list[str]:
        return self._exact.get(syl)
