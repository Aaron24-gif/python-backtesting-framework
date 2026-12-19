"""Read-only data manifest, cutoff enforcement and input-keyed caches (contracts 1 and 6).

* A manifest names feed, account type, symbol, quote side, precision, session, timezone,
  source hashes, cutoff and transform version.
* `bounded_check` REFUSES an array whose last stamp passes the cutoff or that intersects a
  blocked range. It never slices a longer array down: a physically bounded input is required.
* Cache entries are keyed by every input (source hashes, code hash, settings, partition,
  cutoff). A key mismatch is a miss; an entry whose stored cutoff or key differs is rejected.
* Every request is logged, refusals included.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .bars import Bars, DataError


@dataclass(frozen=True)
class Manifest:
    feed: str
    account_type: str
    symbol: str
    quote_side: str               # "bid" | "mid"
    digits: int
    tz: str                       # "UTC" | "America/New_York-wall"
    cutoff_epoch: int             # inclusive last allowed minute start, in the tz above
    source_sha256: tuple = ()
    transform: str = ""
    zero_spread: str = "unknown"
    blocked: tuple = ()           # ((start_epoch, end_epoch_exclusive), ...)
    spread_rel_bounds: tuple | None = None

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class AccessLog:
    path: Path | None = None
    rows: list = field(default_factory=list)

    def log(self, **kw):
        kw["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.rows.append(kw)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(kw, default=str) + "\n")


def bounded_check(b: Bars, m: Manifest, log: AccessLog | None = None, purpose: str = "") -> Bars:
    """Accept bars only if physically bounded by the manifest cutoff and outside blocked ranges."""
    def refuse(msg):
        if log is not None:
            log.log(symbol=m.symbol, feed=m.feed, purpose=purpose, decision="REFUSED", reason=msg)
        raise DataError(msg)
    if b.n and int(b.t[-1]) > m.cutoff_epoch:
        refuse(f"input extends past cutoff ({int(b.t[-1])} > {m.cutoff_epoch}); supply a physically cut file")
    for a, e in m.blocked:
        if np.any((b.t >= a) & (b.t < e)):
            refuse(f"input intersects blocked range [{a}, {e})")
    if b.tz != m.tz:
        refuse(f"bar clock {b.tz!r} differs from manifest clock {m.tz!r}")
    if log is not None:
        log.log(symbol=m.symbol, feed=m.feed, purpose=purpose, decision="ACCEPTED",
                rows=int(b.n), first=int(b.t[0]) if b.n else None, last=int(b.t[-1]) if b.n else None,
                manifest=m.key())
    return b


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(chunk)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def cache_key(manifest: Manifest, code_hash: str, settings: dict, partition: str) -> str:
    blob = json.dumps(dict(m=manifest.key(), code=code_hash, settings=settings, part=partition,
                           cutoff=manifest.cutoff_epoch), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


class Cache:
    """In-memory or on-disk npz cache that verifies its full key and cutoff on every read."""

    def __init__(self, root: Path | None = None):
        self.root = root
        self.mem: dict = {}

    def put(self, key: str, cutoff: int, arrays: dict):
        rec = dict(arrays, __key__=np.array(key), __cutoff__=np.array(cutoff))
        if self.root is None:
            self.mem[key] = rec
        else:
            np.savez(self.root / f"{key}.npz", **rec)

    def get(self, key: str, cutoff: int):
        if self.root is None:
            rec = self.mem.get(key)
        else:
            p = self.root / f"{key}.npz"
            rec = dict(np.load(p)) if p.exists() else None
        if rec is None:
            return None
        if str(rec["__key__"]) != key or int(rec["__cutoff__"]) != cutoff:
            raise DataError("stale cache entry: key or cutoff mismatch")
        if "t" in rec and len(rec["t"]) and int(np.max(rec["t"])) > cutoff:
            raise DataError("cache entry contains data past its cutoff")
        return {k: v for k, v in rec.items() if not k.startswith("__")}
