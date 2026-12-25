"""On-disk token shard format.

A dataset directory holds:
  shard_00000.bin      flat token array (uint16 if vocab <= 65536, else uint32), mmap-able
  shard_00000.idx.npy  uint64 offsets (within the shard) where documents start
  manifest.json        written last and atomically; a dataset exists only if it exists

Samples are fixed windows of seq_len+1 tokens inside one shard (no window crosses shards), so
the sample count is derived at load time and one dataset serves any seq_len.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from phoenix.data.order import samples_in_shard

FORMAT = "phoenix-tokens"
VERSION = 1
MANIFEST = "manifest.json"


def token_dtype(vocab_size: int) -> np.dtype:
    return np.dtype(np.uint16) if vocab_size <= 1 << 16 else np.dtype(np.uint32)


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class ShardInfo:
    name: str
    ntokens: int
    ndocs: int
    nbytes: int
    sha256: str

    @property
    def idx_name(self) -> str:
        return self.name.replace(".bin", ".idx.npy")


@dataclass(frozen=True)
class DatasetManifest:
    vocab_size: int
    eos_id: int
    dtype: str
    tokenizer: str
    shards: tuple[ShardInfo, ...]
    source: dict[str, Any]

    @property
    def total_tokens(self) -> int:
        return sum(s.ntokens for s in self.shards)

    @property
    def dataset_id(self) -> str:
        """Content identity: hash of the shard hashes in order (16 hex chars)."""
        h = hashlib.sha256("".join(s.sha256 for s in self.shards).encode()).hexdigest()
        return h[:16]

    def shard_samples(self, seq_len: int) -> list[int]:
        return [samples_in_shard(s.ntokens, seq_len) for s in self.shards]

    def to_json(self, seq_lens: tuple[int, ...] = (128, 2048)) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "dataset_id": self.dataset_id,
            "tokenizer": self.tokenizer,
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "dtype": self.dtype,
            "total_tokens": self.total_tokens,
            # Informational: the loader derives these from ntokens for any seq_len.
            "sample_counts": {str(L): sum(self.shard_samples(L)) for L in seq_lens},
            "source": self.source,
            "shards": [s.__dict__ for s in self.shards],
        }

    @classmethod
    def load(cls, root: str | Path) -> DatasetManifest:
        path = Path(root) / MANIFEST
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: dataset incomplete or not prepared")
        raw = json.loads(path.read_text())
        if raw.get("format") != FORMAT or raw.get("version") != VERSION:
            raise ValueError(
                f"unsupported dataset format {raw.get('format')} v{raw.get('version')}"
            )
        return cls(
            vocab_size=raw["vocab_size"],
            eos_id=raw["eos_id"],
            dtype=raw["dtype"],
            tokenizer=raw["tokenizer"],
            shards=tuple(ShardInfo(**s) for s in raw["shards"]),
            source=raw.get("source", {}),
        )


class ShardWriter:
    """Accumulates documents into fixed-size token shards; writes the manifest on close().

    Each shard is written as tmp -> fsync -> rename, and the manifest goes last, so an
    interrupted prep never leaves something that looks like a complete dataset.
    """

    def __init__(
        self,
        out: str | Path,
        vocab_size: int,
        eos_id: int,
        tokenizer: str,
        shard_tokens: int,
        source: dict[str, Any],
    ) -> None:
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / MANIFEST).exists():
            raise FileExistsError(f"{self.out} already holds a dataset; remove it first")
        self.vocab_size, self.eos_id, self.tokenizer = vocab_size, eos_id, tokenizer
        self.dtype = token_dtype(vocab_size)
        self.shard_tokens = shard_tokens
        self.source = source
        self._buf = np.empty(shard_tokens, dtype=self.dtype)
        self._fill = 0
        self._doc_starts: list[int] = []
        self.shards: list[ShardInfo] = []

    def add_document(self, tokens: np.ndarray) -> None:
        """Append one document; the caller includes the trailing EOS."""
        tokens = np.asarray(tokens)
        if tokens.size and int(tokens.max()) >= self.vocab_size:
            raise ValueError("token id >= vocab_size")
        self._doc_starts.append(self._fill)
        i = 0
        while i < tokens.size:
            take = min(tokens.size - i, self.shard_tokens - self._fill)
            self._buf[self._fill : self._fill + take] = tokens[i : i + take]
            self._fill += take
            i += take
            if self._fill == self.shard_tokens:
                self._flush()

    def _flush(self) -> None:
        if self._fill == 0:
            return
        name = f"shard_{len(self.shards):05d}.bin"
        data = self._buf[: self._fill].tobytes()
        atomic_write_bytes(self.out / name, data)
        starts = np.asarray([s for s in self._doc_starts if s < self._fill], dtype=np.uint64)
        idx_name = name.replace(".bin", ".idx.npy")
        tmp = self.out / (idx_name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, starts)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.out / idx_name)
        self.shards.append(
            ShardInfo(
                name=name,
                ntokens=self._fill,
                ndocs=len(starts),
                nbytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
        self._fill = 0
        self._doc_starts = []

    def close(self) -> DatasetManifest:
        self._flush()
        m = DatasetManifest(
            vocab_size=self.vocab_size,
            eos_id=self.eos_id,
            dtype=self.dtype.name,
            tokenizer=self.tokenizer,
            shards=tuple(self.shards),
            source=self.source,
        )
        atomic_write_bytes(self.out / MANIFEST, json.dumps(m.to_json(), indent=1).encode())
        return m


def open_shard(path: Path, dtype: str) -> np.memmap:
    return np.memmap(path, dtype=np.dtype(dtype), mode="r")


def verify_dataset(root: str | Path) -> list[str]:
    """Re-hash every shard; returns names whose sha256 or size doesn't match the manifest."""
    root = Path(root)
    m = DatasetManifest.load(root)
    bad = []
    for s in m.shards:
        p = root / s.name
        if not p.exists() or p.stat().st_size != s.nbytes or sha256_file(p) != s.sha256:
            bad.append(s.name)
    return bad
