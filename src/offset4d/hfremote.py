"""Read ColliderML Release-1 parquet shards over HTTP range requests, in memory only (nothing written to disk).

Adapted from reviews/round2_fable/scripts/hfpq.py (round-2 review), unchanged in behaviour.
"""
from __future__ import annotations

import io
import time

import pyarrow as pa
import pyarrow.parquet as pq
import requests

BASE = "https://huggingface.co/datasets/CERN/ColliderML-Release-1/resolve/main/data/"


class HttpFile(io.RawIOBase):
    def __init__(self, url: str, block: int = 4 << 20):
        self.url = url
        self.s = requests.Session()
        self.pos = 0
        self.block = block
        self.cache: dict[int, bytes] = {}
        self.nbytes = 0
        self.size = self._size()

    def _req(self, headers):
        last = None
        for a in range(8):
            try:
                r = self.s.get(self.url, headers=headers, timeout=120, allow_redirects=True)
                r.raise_for_status()
                return r
            except Exception as e:  # network hiccup: retry with back-off
                last = e
                time.sleep(1.5 * (a + 1))
        raise last

    def _size(self) -> int:
        return int(self._req({"Range": "bytes=0-0"}).headers["Content-Range"].split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, a, b):
        d = self._req({"Range": f"bytes={a}-{b - 1}"}).content
        self.nbytes += len(d)
        return d

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        a, b = self.pos, min(self.pos + n, self.size)
        if b <= a:
            return b""
        if b - a >= self.block:
            d = self._get(a, b)
        else:
            out, p = bytearray(), a
            while p < b:
                k = p // self.block
                if k not in self.cache:
                    self.cache[k] = self._get(k * self.block, min((k + 1) * self.block, self.size))
                blk = self.cache[k]
                o = p - k * self.block
                take = min(len(blk) - o, b - p)
                out += blk[o:o + take]
                p += take
            d = bytes(out)
        self.pos = b
        return d

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def open_shard(config: str, shard: int = 0, n_shards: int = 1000):
    """ParquetFile of one shard of a Release-1 config, e.g. ('pileup_only_pu0_tracker_hits', 0)."""
    f = HttpFile(f"{BASE}{config}/train-{shard:05d}-of-{n_shards:05d}.parquet")
    return pq.ParquetFile(pa.PythonFile(f, mode="r")), f
