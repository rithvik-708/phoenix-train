"""Local shard cache: LRU by bytes, background prefetch, verified atomic fills.

The source is a directory that may be slow or remote (a network mount today, S3/MinIO later).
Shards are copied into `cache_dir` as tmp -> sha256 check -> rename, so a file in the cache is
always complete and verified. The loader namespaces the cache by dataset_id
(cache_dir/<dataset_id>/rank{r}), so files left by another dataset with the same shard names and
sizes are never adopted. Total bytes in the cache never exceed `limit_bytes`: space is
reserved *before* a copy starts, evicting least-recently-used shards that aren't protected.

One cache per rank (limit split W ways): ranks never evict each other's
files. A shared per-node cache would save disk but needs cross-process eviction; not worth it
before the S3 tier exists (see DESIGN.md).
"""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
import threading
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phoenix.data.shards import DatasetManifest, open_shard


class CacheFullError(RuntimeError):
    pass


class CorruptShardError(RuntimeError):
    pass


@dataclass
class CacheStats:
    """Counted once per shard *load* (each time a shard enters the cache and is first used),
    classified by how the training path found it. Repeat reads of a resident shard within its
    residency are `reuses` and don't count toward the hit rate."""

    hits: int = 0  # resident (prefetched or adopted) before the first use
    waits: int = 0  # prefetch still in flight at first use (latency partially hidden)
    misses: int = 0  # not prefetched: fetched synchronously on the training path
    reuses: int = 0
    fetched_bytes: int = 0
    evictions: int = 0
    peak_bytes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.waits + self.misses
        return self.hits / total if total else 0.0


class ShardCache:
    def __init__(
        self,
        manifest: DatasetManifest,
        source_dir: str | Path,
        cache_dir: str | Path,
        limit_bytes: int,
        verify: bool = True,
        prefetch: bool = True,
    ) -> None:
        self.m = manifest
        self.src = Path(source_dir)
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.limit = int(limit_bytes)
        self.verify = verify
        self.stats = CacheStats()
        self._lock = threading.Lock()
        self._resident: OrderedDict[int, int] = OrderedDict()  # shard -> bytes, LRU first
        self._inflight: dict[int, Future[None]] = {}
        self._reserved = 0
        self._protected: set[int] = set()
        self._used_since_load: set[int] = set()  # resident shards already counted in stats
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shard-prefetch")
        self._prefetch = prefetch
        self._adopt_existing()

    # ------------------------------------------------------------------ bookkeeping
    def _used(self) -> int:
        return sum(self._resident.values()) + self._reserved

    def used_bytes(self) -> int:
        with self._lock:
            return self._used()

    def on_disk_bytes(self) -> int:
        """Bytes actually on disk, including in-flight .part files (which a background fetch
        may rename or delete while we list)."""
        total = 0
        for p in self.dir.iterdir():
            try:
                total += p.stat().st_size
            except FileNotFoundError:
                continue
        return total

    def _adopt_existing(self) -> None:
        """Keep complete shards from a previous run; drop tmp files and strangers."""
        by_name = {s.name: i for i, s in enumerate(self.m.shards)}
        for p in sorted(self.dir.iterdir()):
            i = by_name.get(p.name)
            if i is None or p.stat().st_size != self.m.shards[i].nbytes:
                p.unlink()
                continue
            self._resident[i] = self.m.shards[i].nbytes
        while self._used() > self.limit and self._resident:
            self._evict_one(set())

    def _evict_one(self, protect: set[int]) -> bool:
        for i in self._resident:
            if i not in protect:
                del self._resident[i]
                self._used_since_load.discard(i)
                (self.dir / self.m.shards[i].name).unlink(missing_ok=True)
                self.stats.evictions += 1
                return True
        return False

    def _reserve(self, nbytes: int, protect: set[int]) -> None:
        """Make room for nbytes (lock held). Raises CacheFullError if impossible."""
        if nbytes > self.limit:
            raise CacheFullError(f"shard of {nbytes} B exceeds cache limit {self.limit} B")
        while self._used() + nbytes > self.limit:
            if not self._evict_one(protect):
                raise CacheFullError(
                    f"cache limit {self.limit} B too small: {self._used()} B protected/in use"
                )
        self._reserved += nbytes
        self.stats.peak_bytes = max(self.stats.peak_bytes, self._used())

    # ------------------------------------------------------------------ fetch
    def _fetch(self, i: int) -> None:
        info = self.m.shards[i]
        dst = self.dir / info.name
        tmp = self.dir / (info.name + ".part")
        h = hashlib.sha256()
        try:
            with open(self.src / info.name, "rb") as fsrc, open(tmp, "wb") as fdst:
                while chunk := fsrc.read(1 << 22):
                    h.update(chunk)
                    fdst.write(chunk)
            if self.verify and h.hexdigest() != info.sha256:
                raise CorruptShardError(f"{info.name}: sha256 mismatch from source")
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            with self._lock:
                self._reserved -= info.nbytes
            raise
        with self._lock:
            self._reserved -= info.nbytes
            self._resident[i] = info.nbytes
            self.stats.fetched_bytes += info.nbytes

    def _done(self, i: int, fut: Future[None]) -> None:
        with self._lock:
            if self._inflight.get(i) is fut:
                del self._inflight[i]

    # ------------------------------------------------------------------ API
    def protect(self, shards: Iterable[int]) -> None:
        """Shards that must not be evicted (the current block)."""
        with self._lock:
            self._protected = set(int(s) for s in shards)

    def get(self, i: int) -> np.memmap:
        """Memory-map shard i, fetching it if needed. Safe while it is being prefetched."""
        i = int(i)
        counted = False
        while True:
            with self._lock:
                if i in self._resident:
                    self._resident.move_to_end(i)
                    if not counted:
                        if i in self._used_since_load:
                            self.stats.reuses += 1
                        else:
                            self.stats.hits += 1
                    self._used_since_load.add(i)
                    # Opening under the lock: eviction can't unlink between check and open.
                    # Once mapped, the data stays valid even if the file is later evicted.
                    return open_shard(self.dir / self.m.shards[i].name, self.m.dtype)
                fut = self._inflight.get(i)
                if fut is None:
                    if not counted:
                        self.stats.misses += 1
                    self._reserve(self.m.shards[i].nbytes, self._protected | {i})
                elif not counted:
                    self.stats.waits += 1
            counted = True
            if fut is not None:
                fut.result()
            else:
                self._fetch(i)

    def prefetch(self, shards: Iterable[int]) -> None:
        """Queue background fetches in priority order; stops at the first shard that won't fit.

        `shards` is ordered by when they'll be needed. Fetching a later shard must never evict
        an earlier one: everything already seen in this window is protected along with the
        current block. (Without this, crossing into block b and prefetching block b+1 could
        evict a shard of block b itself, turning it into a synchronous miss. POSTMORTEM.)
        """
        if not self._prefetch:
            return
        window: set[int] = set()
        for s in shards:
            i = int(s)
            window.add(i)
            with self._lock:
                if i in self._resident or i in self._inflight:
                    continue
                try:
                    self._reserve(self.m.shards[i].nbytes, self._protected | window)
                except CacheFullError:
                    return
                fut = self._pool.submit(self._fetch, i)
                self._inflight[i] = fut
            fut.add_done_callback(functools.partial(self._done, i))

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def clear(self) -> None:
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)
