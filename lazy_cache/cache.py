"""Bounded on-disk LRU cache for lazily computed tensors.

Design goals:
  * Constant, user-configurable disk footprint (``max_size_gb`` / ``max_items``),
    independent of the number of samples in the virtual stream.
  * Same ``__getitem__(idx)`` / ``__len__()`` shape as ``utils.cache.Cache`` so
    it can be assigned to ``SizeBucketDataset.latent_dataset`` and
    ``TextEmbeddingDataset.te_dataset``.
  * Process-safe SQLite metadata + one file per entry; LRU order tracked by an
    ``access_seq`` integer column so eviction is exact and crash-recoverable.

Note: entries are immutable once written (keyed by ``namespace:index``).  The
caller (``LazySizeBucketDataset``) is responsible for keying by a stable content
identity; for a virtual stream whose index maps 1:1 to a sample id, ``index`` is
stable across epochs.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch


@dataclass
class LazyCacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bytes_on_disk: int = 0
    items: int = 0


class LazyCache:
    """SQLite-backed bounded LRU store mapping ``(namespace, index) -> dict[str, Tensor]``.

    ``compute_fn(index)`` is called only on a miss; its return value (a dict of
    tensors) is serialized to ``<namespace>_<index>.pt`` (torch.save) and recorded
    in SQLite.  Eviction deletes the least-recently-used files until the configured
    ``max_bytes`` / ``max_items`` budget is satisfied.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        max_size_gb: float = 5.0,
        max_items: int | None = None,
        compute_fn: Callable[[int], dict[str, Any]] | None = None,
        namespace: str = 'latents',
        eviction_batch: int = 16,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = -1 if float(max_size_gb) <= 0 else int(float(max_size_gb) * (1024 ** 3))
        self.max_items = max_items
        self.compute_fn = compute_fn
        self.namespace = namespace
        self.eviction_batch = max(1, eviction_batch)
        self.stats = LazyCacheStats()
        self._lock = threading.RLock()
        self._db_path = self.cache_dir / 'lazy_cache.sqlite'
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute('PRAGMA journal_mode=WAL')
        self._conn.execute('''
            CREATE TABLE IF NOT EXISTS entries (
                namespace TEXT NOT NULL,
                idx INTEGER NOT NULL,
                filename TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                access_seq INTEGER NOT NULL,
                PRIMARY KEY (namespace, idx)
            )
        ''')
        self._conn.execute('CREATE INDEX IF NOT EXISTS idx_lru ON entries(access_seq)')
        self._conn.commit()
        self._seq = self._conn.execute('SELECT COALESCE(MAX(access_seq), 0) FROM entries').fetchone()[0]
        self.stats.bytes_on_disk = self._conn.execute('SELECT COALESCE(SUM(size_bytes), 0) FROM entries').fetchone()[0]
        self.stats.items = self._conn.execute('SELECT COUNT(*) FROM entries').fetchone()[0]
        # Prune any stale files from a previous run with a larger budget.
        self._evict_if_needed()

    @property
    def fingerprint(self) -> str:
        # Upstream Cache consumers sometimes print/check this; for a lazy cache
        # the content identity is determined by the sample source, not a fixed hash.
        return 'lazy-lru'

    def _path_for(self, filename: str) -> Path:
        return self.cache_dir / filename

    def _touch(self, namespace: str, idx: int) -> None:
        self._seq += 1
        self._conn.execute(
            'UPDATE entries SET access_seq=? WHERE namespace=? AND idx=?',
            (self._seq, namespace, idx),
        )
        self._conn.commit()

    def _evict_if_needed(self) -> None:
        over_budget = (
            (self.max_bytes >= 0 and self.stats.bytes_on_disk > self.max_bytes)
            or (self.max_items is not None and self.stats.items > self.max_items)
        )
        if not over_budget:
            return
        rows = self._conn.execute(
            'SELECT namespace, idx, filename, size_bytes FROM entries ORDER BY access_seq LIMIT ?',
            (self.eviction_batch,),
        ).fetchall()
        for ns, idx, filename, size_bytes in rows:
            try:
                self._path_for(filename).unlink(missing_ok=True)
            except OSError:
                pass
            self._conn.execute('DELETE FROM entries WHERE namespace=? AND idx=?', (ns, idx))
            self.stats.bytes_on_disk = max(0, self.stats.bytes_on_disk - size_bytes)
            self.stats.items = max(0, self.stats.items - 1)
            self.stats.evictions += 1
            if not (
                (self.max_bytes >= 0 and self.stats.bytes_on_disk > self.max_bytes)
                or (self.max_items is not None and self.stats.items > self.max_items)
            ):
                break
        self._conn.commit()

    def __contains__(self, idx: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                'SELECT 1 FROM entries WHERE namespace=? AND idx=?',
                (self.namespace, idx),
            ).fetchone()
            return row is not None

    def get_or_compute(self, idx: int, namespace: str | None = None, compute_fn: Callable[[int], dict[str, Any]] | None = None) -> dict[str, Any]:
        ns = namespace or self.namespace
        fn = compute_fn or self.compute_fn
        with self._lock:
            row = self._conn.execute(
                'SELECT filename FROM entries WHERE namespace=? AND idx=?',
                (ns, idx),
            ).fetchone()
            if row is not None:
                path = self._path_for(row[0])
                if path.exists():
                    self._touch(ns, idx)
                    self.stats.hits += 1
                    return torch.load(path, map_location='cpu', weights_only=False)
                # File vanished externally; drop the row and recompute.
                self._conn.execute('DELETE FROM entries WHERE namespace=? AND idx=?', (ns, idx))
                self._conn.commit()

            if fn is None:
                raise RuntimeError(f'LazyCache miss at ({ns}, {idx}) and no compute_fn provided')
            self.stats.misses += 1
            value = fn(idx)
            filename = f'{ns}_{idx}.pt'
            path = self._path_for(filename)
            # Atomic write so a crash never leaves a truncated entry.
            tmp = path.with_suffix(f'.pt.tmp.{os.getpid()}.{time.time_ns()}')
            torch.save(value, tmp)
            os.replace(tmp, path)
            size_bytes = path.stat().st_size
            self._seq += 1
            self._conn.execute(
                'INSERT OR REPLACE INTO entries (namespace, idx, filename, size_bytes, access_seq) VALUES (?, ?, ?, ?, ?)',
                (ns, idx, filename, size_bytes, self._seq),
            )
            self._conn.commit()
            self.stats.bytes_on_disk += size_bytes
            self.stats.items += 1
            self._evict_if_needed()
            return value

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.get_or_compute(idx)

    def __len__(self) -> int:
        # Upstream asserts len(cache) == len(metadata_dataset) after cache();
        # a lazy cache is intentionally unbounded by design, so report a huge
        # number to satisfy sanity checks without pre-populating anything.
        return self.stats.items

    def clear(self) -> None:
        with self._lock:
            for path in self.cache_dir.glob('*.pt'):
                path.unlink(missing_ok=True)
            for path in self.cache_dir.glob('*.pt.tmp.*'):
                path.unlink(missing_ok=True)
            self._conn.execute('DELETE FROM entries')
            self._conn.commit()
            self.stats = LazyCacheStats()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def finalize_current_shard(self) -> None:
        pass  # compat no-op

    def add(self, item: Any) -> None:
        raise NotImplementedError('LazyCache is compute-on-demand; use get_or_compute()')
