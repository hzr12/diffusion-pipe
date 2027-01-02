"""Bounded on-disk LRU cache for lazily computed tensors.

Design goals:
  * Constant, user-configurable disk footprint (``max_size_gb`` / ``max_items``),
    independent of the number of samples in the virtual stream.
  * Same ``__getitem__(idx)`` / ``__len__()`` shape as ``utils.cache.Cache`` so
    it can be assigned to ``SizeBucketDataset.latent_dataset`` and
    ``TextEmbeddingDataset.te_dataset``.
  * Process-safe SQLite metadata + one file per entry; LRU order tracked by an
    ``access_seq`` integer column so eviction is exact and crash-recoverable.

All instances that point at the same ``cache_dir`` share one SQLite database and
``max_size_gb`` / ``max_items`` are enforced across ALL namespaces in that
database (latents + every text-encoder embedding together), so the configured
budget is truly the total on-disk footprint.

Budget semantics:
  * ``max_size_gb > 0``: byte cap (in GiB).
  * ``max_size_gb < 0``: no byte cap (requires ``max_items``).
  * ``max_size_gb == 0``: no byte cap, but requires ``max_items`` (an unlimited
    cache is never created by accident).
"""

from __future__ import annotations

import hashlib
import os
import re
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
        max_size_gb = float(max_size_gb)
        if max_items is not None:
            max_items = int(max_items)
            if max_items <= 0:
                raise ValueError(f'max_items must be > 0, got {max_items}')
        if max_size_gb > 0:
            self.max_bytes: int | None = int(max_size_gb * (1024 ** 3))
        else:
            if max_items is None:
                raise ValueError(
                    'lazy_cache needs a positive max_size_gb, or max_items when '
                    'max_size_gb is <= 0 (refusing to create an unbounded cache)')
            self.max_bytes = None
        self.max_items = max_items
        self.compute_fn = compute_fn
        self.namespace = namespace
        self.eviction_batch = max(1, eviction_batch)
        self.stats = LazyCacheStats()
        self._lock = threading.RLock()
        self._db_path = self.cache_dir / 'lazy_cache.sqlite'
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False, timeout=30.0)
        self._conn.execute('PRAGMA journal_mode=WAL')
        self._conn.execute('PRAGMA busy_timeout=30000')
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
        # Remove temp files left behind by a crashed write.
        now = time.time()
        for tmp in self.cache_dir.glob('*.pt.tmp.*'):
            try:
                if now - tmp.stat().st_mtime > 3600:
                    tmp.unlink(missing_ok=True)
            except OSError:
                pass
        self._refresh_stats()
        self._evict_if_needed()

    @property
    def fingerprint(self) -> str:
        # Upstream Cache consumers sometimes print/check this; for a lazy cache
        # the content identity is determined by the sample source, not a fixed hash.
        return 'lazy-lru'

    def _path_for(self, filename: str) -> Path:
        return self.cache_dir / filename

    def _totals(self) -> tuple[int, int]:
        row = self._conn.execute(
            'SELECT COALESCE(SUM(size_bytes), 0), COUNT(*) FROM entries'
        ).fetchone()
        return int(row[0]), int(row[1])

    def _refresh_stats(self) -> tuple[int, int]:
        total_bytes, total_items = self._totals()
        self.stats.bytes_on_disk = total_bytes
        self.stats.items = total_items
        return total_bytes, total_items

    def _next_seq(self) -> int:
        row = self._conn.execute('SELECT COALESCE(MAX(access_seq), 0) FROM entries').fetchone()
        return int(row[0]) + 1

    def _touch(self, namespace: str, idx: int) -> None:
        seq = self._next_seq()
        self._conn.execute(
            'UPDATE entries SET access_seq=? WHERE namespace=? AND idx=?',
            (seq, namespace, idx),
        )
        self._conn.commit()

    def _over_budget(self, total_bytes: int, total_items: int) -> bool:
        return (
            (self.max_bytes is not None and total_bytes > self.max_bytes)
            or (self.max_items is not None and total_items > self.max_items)
        )

    def _evict_if_needed(self) -> None:
        """Delete least-recently-used entries across all namespaces until within budget."""
        total_bytes, total_items = self._refresh_stats()
        while self._over_budget(total_bytes, total_items):
            rows = self._conn.execute(
                'SELECT namespace, idx, filename, size_bytes FROM entries '
                'ORDER BY access_seq LIMIT ?',
                (self.eviction_batch,),
            ).fetchall()
            if not rows:
                break
            for ns, idx, filename, size_bytes in rows:
                try:
                    self._path_for(filename).unlink(missing_ok=True)
                except OSError:
                    pass
                self._conn.execute(
                    'DELETE FROM entries WHERE namespace=? AND idx=?', (ns, idx))
                total_bytes = max(0, total_bytes - int(size_bytes))
                total_items = max(0, total_items - 1)
                self.stats.evictions += 1
                if not self._over_budget(total_bytes, total_items):
                    break
            self._conn.commit()
        self.stats.bytes_on_disk = total_bytes
        self.stats.items = total_items

    def __contains__(self, idx: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                'SELECT 1 FROM entries WHERE namespace=? AND idx=?',
                (self.namespace, idx),
            ).fetchone()
            return row is not None

    def contains(self, idx: int, namespace: str | None = None) -> bool:
        """Cheap existence probe (no torch.load, no LRU touch).

        Used by the background prefetch workers: if the latent is already on
        disk there is no reason to download/decode the image again.
        """
        ns = namespace or self.namespace
        with self._lock:
            row = self._conn.execute(
                'SELECT filename FROM entries WHERE namespace=? AND idx=?',
                (ns, idx),
            ).fetchone()
            if row is None:
                return False
            path = self._path_for(row[0])
            if path.exists():
                return True
            self._conn.execute('DELETE FROM entries WHERE namespace=? AND idx=?', (ns, idx))
            self._conn.commit()
            return False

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
            # Filenames must be valid on Windows too: sanitize the namespace and
            # append a short hash so two namespaces can never map to one file.
            safe_ns = re.sub(r'[^A-Za-z0-9_.-]', '_', ns)
            file_ns = f'{safe_ns}_{hashlib.sha1(ns.encode("utf-8")).hexdigest()[:8]}'
            filename = f'{file_ns}_{idx}.pt'
            path = self._path_for(filename)
            # Atomic write so a crash never leaves a truncated entry.
            tmp = path.with_suffix(f'.pt.tmp.{os.getpid()}.{time.time_ns()}')
            torch.save(value, tmp)
            os.replace(tmp, path)
            size_bytes = path.stat().st_size
            seq = self._next_seq()
            old = self._conn.execute(
                'SELECT size_bytes FROM entries WHERE namespace=? AND idx=?', (ns, idx)
            ).fetchone()
            self._conn.execute(
                'INSERT OR REPLACE INTO entries (namespace, idx, filename, size_bytes, access_seq) VALUES (?, ?, ?, ?, ?)',
                (ns, idx, filename, size_bytes, seq),
            )
            self._conn.commit()
            self._refresh_stats()
            self._evict_if_needed()
            return value

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.get_or_compute(idx)

    def __len__(self) -> int:
        with self._lock:
            return self._refresh_stats()[1]

    def clear(self) -> None:
        """Remove entries of this instance's namespace only."""
        with self._lock:
            rows = self._conn.execute(
                'SELECT filename FROM entries WHERE namespace=?', (self.namespace,)
            ).fetchall()
            for (filename,) in rows:
                try:
                    self._path_for(filename).unlink(missing_ok=True)
                except OSError:
                    pass
            self._conn.execute('DELETE FROM entries WHERE namespace=?', (self.namespace,))
            self._conn.commit()
            self.stats = LazyCacheStats()
            self._refresh_stats()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def finalize_current_shard(self) -> None:
        pass  # compat no-op

    def add(self, item: Any) -> None:
        raise NotImplementedError('LazyCache is compute-on-demand; use get_or_compute()')
