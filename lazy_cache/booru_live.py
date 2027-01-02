"""Standalone streaming booru SampleSource for Form-B lazy caching.

Inspired by (but independent of) the live_index / live_stream pattern: a
background thread scans danbooru2026 / gelbooru2026 metadata parquet over
HTTP Range (zero disk), captions are fetched lazily per row group with an LRU,
and images are read on demand from the WebDataset tar shards via Range-capable
HTTP streaming (tar member index built once per shard, then only the requested
member's bytes are fetched).

This module has NO dependency on any project other than diffusion-pipe's own
lazy_cache plugin interface; third-party deps are `requests`, `pyarrow`,
`Pillow`.

[source] config keys:
    plugin = 'booru_live'   (or 'lazy_cache.booru_live:build_source')
    sources = ['danbooru2026', 'gelbooru2026']
    data_source = 'modelscope' | 'hf'   (default 'hf')
    buckets = {'sfw': 50000, 'nsfw': 0}  (target counts per bucket)
    max_samples = 100000     (virtual dataset length, default 100000)
    max_side = 1024          (downscale long edge on decode)
    seed = 42
    caption_prefix = ''
"""

from __future__ import annotations

import io
import json as _json
import math
import os
import random
import tarfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import requests
from PIL import Image

from .source import Sample, SampleSource, register_source

MIRROR = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')
MODELSCOPE = os.environ.get('MODELSCOPE_ENDPOINT', 'https://modelscope.cn').rstrip('/')
DANBOORU_REPO = 'nyanko-devs/danbooru2026'
GELBOORU_REPO = 'nyanko-devs/gelbooru2026'
MS_DANBOORU = 'mirror013/danbooru2026'
ESSENCE_REPO = 'RicemanT/booru-essence-2026-tars'
ESSENCE_SHARDS = 48
# Same 41,598 essence images as the tar shards above, but stored as individual
# files so a single image is one plain HTTP GET (no tar scanning at all).
ESSENCE_IMAGES_REPO = 'Clybius/booru-essence-images'
# Metadata (md5, image_path, caption, rating, source, shard) for the 41,598
# essence-2026 samples; two small parquet files, no tar needed.
ESSENCE_META_REPO = 'RicemanT/booru-essence-2026'
# Danbooru tar member offset index (id, tar, offset, size) maintained by the
# community; lets us read a single image with one HTTP Range request instead
# of scanning a 3.6 GB tar header by header.
DANBOORU_INDEX_REPOS = (
    ('petersunde/danbooru2026-index', 'tar-index.parquet',
     {'id': 'id', 'shard': 'shard', 'offset': 'offset_bytes', 'size': 'length_bytes'}),
    ('carterprince/danbooru2026-tar-index', 'index.parquet',
     {'id': 'id', 'shard': 'tar', 'offset': 'offset', 'size': 'size'}),
)

_SFW = {'g', 'general', 's', 'sensitive'}
_NSFW = {'q', 'questionable', 'e', 'explicit'}
MINOR_TAG_BLOCKLIST = {
    'loli', 'lolicon', 'shota', 'shotacon', 'child', 'childlike', 'toddler',
    'infant', 'underage', 'baby', 'elementary_school', 'kindergarten', 'preschool',
}


def _tls_verify() -> bool:
    # Secure by default. Set BOORU_LIVE_TLS_VERIFY=0 only for a trusted mirror
    # with broken certificate chains.
    return os.environ.get('BOORU_LIVE_TLS_VERIFY', '1').lower() not in ('0', 'false', 'no', 'off')


def _session() -> requests.Session:
    s = requests.Session()
    s.verify = _tls_verify()
    return s


def _ms_url(repo_id: str, path: str) -> str:
    return f'{MODELSCOPE}/api/v1/datasets/{repo_id}/repo?Revision=master&FilePath={path}'


def _rating_bucket(rating: str) -> str | None:
    r = (rating or '').strip().lower()
    if r in _SFW:
        return 'sfw'
    if r in _NSFW:
        return 'nsfw'
    return None


def _has_minor_tag(tags) -> bool:
    if not tags:
        return False
    for t in tags:
        t = str(t).strip().lower()
        if t in MINOR_TAG_BLOCKLIST or any(k in t for k in ('loli', 'shota', 'underage')):
            return True
    return False


def tags_to_caption(tags, rating: str = 's', max_chars: int = 600) -> str:
    if isinstance(tags, str):
        tags = tags.split()
    tags = [t.strip().lower().replace('_', ' ') for t in tags if t and t.strip()]
    seen, out = set(), []
    for t in tags:
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    prefix = 'nsfw, ' if (rating or 's').lower() in ('e', 'q', 'explicit', 'questionable') else 'safe, '
    return ('best quality, ' + prefix + ', '.join(out))[:max_chars]


class _HTTPRange(io.RawIOBase):
    """Seekable read-only HTTP Range file object (used by pyarrow / tarfile).

    Handles servers that ignore the Range header (status 200) by slicing the
    returned body, and validates that a partial response actually starts at
    ``self.pos``.
    """

    def __init__(self, url: str, timeout: float = 120.0):
        self.s = _session()
        # Metadata files live behind flaky mirrors/CDNs: retry transient
        # failures (502/503/429/connection errors) instead of dying on the
        # first attempt.
        last = None
        r = None
        for attempt in range(5):
            try:
                r = self.s.head(url, allow_redirects=True, timeout=60)
            except Exception as e:  # noqa: BLE001
                last = e
                r = None
                time.sleep(min(8, 2 ** attempt))
                continue
            if r.status_code < 400 or r.status_code not in (408, 425, 429, 500, 502, 503, 504):
                break
            last = IOError(f'HEAD {url} -> {r.status_code}')
            time.sleep(min(8, 2 ** attempt))
        if r is None:
            raise IOError(f'HEAD {url} failed: {last}')
        if r.status_code >= 400:
            raise IOError(f'HEAD {url} -> {r.status_code}')
        self.url = r.url
        self.size = int(r.headers.get('Content-Length', 0) or 0)
        if self.size <= 0:
            # Some CDNs omit Content-Length on HEAD; try a 1-byte GET with Range.
            rr = self.s.get(self.url, headers={'Range': 'bytes=0-0'}, timeout=timeout)
            if rr.status_code == 206:
                cr = rr.headers.get('Content-Range', '')
                if '/' in cr and cr.rsplit('/', 1)[-1].isdigit():
                    self.size = int(cr.rsplit('/', 1)[-1])
                else:
                    self.size = int(rr.headers.get('Content-Length', '0') or 0)
            elif rr.status_code == 200:
                self.size = len(rr.content)
        self.pos = 0
        self.timeout = timeout

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = int(off)
        elif whence == 1:
            self.pos += int(off)
        elif whence == 2:
            self.pos = self.size + int(off)
        else:
            raise ValueError(f'bad whence: {whence}')
        self.pos = max(0, self.pos)
        return self.pos

    def tell(self):
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        if end < start:
            return b''
        last = None
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={'Range': f'bytes={start}-{end}'},
                               timeout=self.timeout)
                if r.status_code == 206:
                    cr = r.headers.get('Content-Range', '')
                    # Content-Range: bytes start-end/total
                    if cr.startswith('bytes '):
                        got_start = cr[6:].split('-', 1)[0]
                        if got_start.isdigit() and int(got_start) != start:
                            raise IOError(f'bad Content-Range {cr!r} for offset {start}')
                    return r.content
                if r.status_code == 200:
                    # Server ignored Range: slice client-side (can be large, but correct).
                    return r.content[start:end + 1]
                if r.status_code == 416:
                    return b''
                raise IOError(f'GET range -> {r.status_code}')
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt == 4:
                    raise
                time.sleep(min(30, 2 ** attempt))
        raise IOError(str(last))

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b''
        end = min(self.pos + n, self.size) - 1
        data = self._fetch(self.pos, end)
        self.pos += len(data)
        return data


class _RangeStream(io.RawIOBase):
    """Read-only file-like HTTP stream with automatic Range resume on disconnect."""

    def __init__(self, url: str, resume_from: int = 0):
        self.url = url
        self.pos = resume_from
        self._s = _session()
        self._r = None
        self._it = None
        self._open()

    def readable(self):
        return True

    def _open(self):
        headers = {'Range': f'bytes={self.pos}-'} if self.pos > 0 else None
        self._r = self._s.get(self.url, stream=True, timeout=120, headers=headers)
        self._r.raise_for_status()
        self._it = self._r.iter_content(1 << 20)
        if self.pos > 0 and self._r.status_code == 200:
            # Server ignored Range and returned the whole file: discard the
            # already-consumed prefix so subsequent bytes stay aligned.
            skip = self.pos
            while skip > 0:
                try:
                    c = next(self._it)
                except StopIteration:
                    break
                if len(c) <= skip:
                    skip -= len(c)
                else:
                    # push back the remainder via a small chain
                    rest = c[skip:]
                    skip = 0
                    orig = self._it

                    def _chain(first=rest, it=orig):
                        yield first
                        yield from it
                    self._it = _chain()
        elif self.pos > 0 and self._r.status_code != 206:
            raise IOError(f'Range request got HTTP {self._r.status_code}')

    def read(self, n=-1):
        if n is None or n < 0:
            chunks = []
            while True:
                try:
                    c = next(self._it)
                    chunks.append(c)
                    self.pos += len(c)
                except StopIteration:
                    break
                except Exception:  # noqa: BLE001
                    try:
                        self._r.close()
                    except Exception:
                        pass
                    time.sleep(2)
                    self._open()
            return b''.join(chunks)
        out = bytearray()
        while len(out) < n:
            try:
                c = next(self._it)
                use = c[:n - len(out)]
                out += use
                self.pos += len(use)
            except StopIteration:
                break
            except Exception:  # noqa: BLE001
                try:
                    self._r.close()
                except Exception:
                    pass
                time.sleep(2)
                self._open()
        return bytes(out)


def _range_stream(url: str, resume_from: int = 0):
    """Return a file-like HTTP Range stream (compatible with tarfile.open)."""
    return _RangeStream(url, resume_from=resume_from)


@dataclass
class _Index:
    """Zero-disk in-memory index of (id, source, bucket, rating, row_group)."""
    sources: list[str]
    targets: dict[str, int]
    caption_cache_rgs: int = 4
    data_source: str = 'hf'
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _entries: dict[int, tuple[str, str, str, int]] = field(default_factory=dict)
    _by_bucket: dict[str, list[int]] = field(default_factory=lambda: {'sfw': [], 'nsfw': []})
    _counts: dict[str, int] = field(default_factory=lambda: {'sfw': 0, 'nsfw': 0})
    _rg_cache: OrderedDict = field(default_factory=OrderedDict)
    _ready: threading.Event = field(default_factory=threading.Event)
    _errors: list[str] = field(default_factory=list)
    # pyarrow ParquetFile / _HTTPRange keep a mutable seek position, so every
    # thread gets its own reader (prefetch workers call caption() concurrently).
    _readers_local: threading.local = field(default_factory=threading.local)
    _caption_inflight: dict = field(default_factory=dict)  # (src, rg) -> threading.Event

    def _note_error(self, msg: str):
        with self._lock:
            self._errors.append(msg)
            if len(self._errors) > 12:
                del self._errors[:-12]

    def start(self):
        t = threading.Thread(target=self._scan, kwargs={'data_source': self.data_source},
                             daemon=True, name='booru-live-index')
        t.start()

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    @property
    def counts(self):
        with self._lock:
            return dict(self._counts)

    def url(self, kind: str, shard: int | None = None, data_source: str | None = None) -> str:
        if kind in ('danbooru2026', 'gelbooru2026'):
            kind = f'{kind}_parquet'
        kind = {'danbooru2026_parquet': 'danbooru_parquet',
                'gelbooru2026_parquet': 'gelbooru_parquet',
                'danbooru2026_tar': 'danbooru_tar',
                'gelbooru2026_tar': 'gelbooru_tar'}.get(kind, kind)
        ds = (data_source or self.data_source or 'hf').lower()
        if kind == 'danbooru_parquet':
            return (_ms_url(MS_DANBOORU, 'metadata/posts-snapshot.parquet') if ds == 'modelscope'
                    else f'{MIRROR}/datasets/{DANBOORU_REPO}/resolve/main/metadata/posts-snapshot.parquet')
        if kind == 'gelbooru_parquet':
            return f'{MIRROR}/datasets/{GELBOORU_REPO}/resolve/main/metadata/posts.parquet'
        if kind == 'danbooru_tar':
            path = f'original/data-{shard:04d}.tar'
            return (_ms_url(MS_DANBOORU, path) if ds == 'modelscope'
                    else f'{MIRROR}/datasets/{DANBOORU_REPO}/resolve/main/{path}')
        if kind == 'gelbooru_tar':
            return f'{MIRROR}/datasets/{GELBOORU_REPO}/resolve/main/original/data-{shard:04d}.tar'
        raise ValueError(kind)

    @staticmethod
    def _read_ids_ratings(pf, rg: int, src: str):
        """Read (ids, ratings) for one row group of either booru layout.

        danbooru2026 : top-level columns  id, rating (string), tag_string (string)
        gelbooru2026 : top-level columns  image_id, extra (struct with rating
                       and tags); there is NO top-level 'rating' column, so
                       selecting ['image_id', 'rating'] silently returns only
                       one column and used to raise 'index out of bounds'.
        """
        if src == 'danbooru2026':
            tbl = pf.read_row_group(rg, columns=['id', 'rating'])
            return tbl.column('id').to_pylist(), tbl.column('rating').to_pylist()
        # Only read the nested rating field (keeps the HTTP payload tiny).
        tbl = pf.read_row_group(rg, columns=['image_id', 'extra.rating'])
        ids = tbl.column('image_id').to_pylist()
        extras = tbl.column('extra').to_pylist()
        ratings = [(e or {}).get('rating') if isinstance(e, dict) else None for e in extras]
        return ids, ratings

    def _scan(self, data_source: str = 'hf'):
        try:
            import pyarrow.parquet as pq
            for src in self.sources:
                url = self.url(f'{src}_parquet', data_source=data_source)
                pf = pq.ParquetFile(_HTTPRange(url))
                for rg in range(pf.metadata.num_row_groups):
                    if all(self._counts[b] >= self.targets.get(b, 10**18) for b in ('sfw', 'nsfw')):
                        break
                    ids, ratings = self._read_ids_ratings(pf, rg, src)
                    with self._lock:
                        for iid, r in zip(ids, ratings):
                            b = _rating_bucket(r)
                            if b is None or self._counts[b] >= self.targets.get(b, 10**18):
                                continue
                            self._entries[int(iid)] = (src, b, r, rg)
                            self._by_bucket[b].append(int(iid))
                            self._counts[b] += 1
        except Exception as e:  # noqa: BLE001
            self._note_error(f'index: {type(e).__name__}: {e}')
            print(f'[booru-live] index error: {e}', flush=True)
        finally:
            self._ready.set()

    def entries_for_source_shard(self, src: str, shard: int) -> list[tuple[int, str, str]]:
        with self._lock:
            return [(iid, e[1], e[2]) for iid, e in self._entries.items()
                    if e[0] == src and iid % 1000 == shard]

    def caption(self, image_id: int, caption_prefix: str = '') -> str | None:
        ent = self._entries.get(image_id)
        if ent is None:
            return None
        src, _, rating, rg = ent
        mapping = self._caption_mapping(src, rg)
        if mapping is None:
            return None
        tags = mapping.get(image_id)
        if tags is None:
            return None
        tag_list = tags.split() if isinstance(tags, str) else (tags or [])
        if _has_minor_tag(tag_list):
            return None
        return caption_prefix + tags_to_caption(tag_list, rating)

    def _caption_mapping(self, src: str, rg: int):
        """Return the caption mapping for (src, rg), fetching it at most once
        at a time and retrying transient network failures.

        Caption reads go over HTTP Range on a multi-hundred-MB parquet and can
        fail transiently (timeouts / 502 / shortened connections).  A failure
        used to make ``caption()`` return None for every sample in that row
        group, which eventually exhausted the 16 candidate picks in
        ``BooruLiveSource.get()`` and killed the training run after hours.
        """
        key = (src, rg)
        with self._lock:
            mapping = self._rg_cache.get(key)
            if mapping is not None:
                self._rg_cache.move_to_end(key)
                return mapping
            waiter = self._caption_inflight.get(key)
            if waiter is None:
                waiter = threading.Event()
                self._caption_inflight[key] = waiter
                owner = True
            else:
                owner = False
        if not owner:
            # Another thread (a prefetch worker / the training thread) is
            # already fetching this row group: wait for it instead of issuing
            # a duplicate HTTP Range read.
            waiter.wait()
            with self._lock:
                mapping = self._rg_cache.get(key)
                if mapping is not None:
                    self._rg_cache.move_to_end(key)
                return mapping
        try:
            mapping = self._fetch_captions(src, rg)
            if mapping is not None:
                with self._lock:
                    self._rg_cache[key] = mapping
                    self._rg_cache.move_to_end(key)
                    while len(self._rg_cache) > self.caption_cache_rgs:
                        self._rg_cache.popitem(last=False)
            return mapping
        finally:
            with self._lock:
                self._caption_inflight.pop(key, None)
            waiter.set()

    def _caption_reader(self, src: str):
        """Return this thread's persistent pyarrow ParquetFile for *src*.

        Before, every row-group caption fetch re-ran HEAD + footer read on a
        multi-GB parquet, costing ~1s extra per new row group.
        """
        readers = getattr(self._readers_local, 'readers', None)
        if readers is None:
            readers = {}
            self._readers_local.readers = readers
        pf = readers.get(src)
        if pf is not None:
            return pf
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(_HTTPRange(self.url(f'{src}_parquet')))
        readers[src] = pf
        return pf

    def _fetch_captions(self, src: str, rg: int) -> dict | None:
        if src not in ('danbooru2026', 'gelbooru2026'):
            self._note_error(f'caption rg{rg}: unknown booru source {src}')
            return None
        last = None
        for attempt in range(3):
            try:
                pf = self._caption_reader(src)
                if src == 'danbooru2026':
                    tbl = pf.read_row_group(rg, columns=['id', 'tag_string'])
                    return {int(i): t for i, t in zip(tbl.column('id').to_pylist(),
                                                      tbl.column('tag_string').to_pylist())}
                # gelbooru2026: id column is image_id; tags live in the nested
                # 'extra' struct field 'tags' (a list of strings) — there is no
                # top-level 'extra.tags' column.
                tbl = pf.read_row_group(rg, columns=['image_id', 'extra.tags'])
                out = {}
                for i, e in zip(tbl.column('image_id').to_pylist(), tbl.column('extra').to_pylist()):
                    out[int(i)] = (e or {}).get('tags') if isinstance(e, dict) else None
                return out
            except Exception as e:  # noqa: BLE001
                last = e
                # Drop this thread's reader: its HTTP Range stream / connection
                # may be in an undefined state, so the retry opens a fresh one.
                readers = getattr(self._readers_local, 'readers', None)
                if readers is not None:
                    readers.pop(src, None)
                if attempt < 2:
                    time.sleep(min(8.0, 1.5 * (2 ** attempt)))
        msg = f'caption {src} rg{rg}: {type(last).__name__}: {last}'
        self._note_error(msg)
        print(f'[booru-live] {msg} (gave up after retries)', flush=True)
        return None


class _DanbooruTarIndex:
    """Lookup (tar, offset, size) for a danbooru post id from a public index.

    Index files are sorted by id with per-row-group min/max stats, so one id
    lookup reads a single row group via HTTP Range (a few hundred KB) after
    the small footer has been fetched.  Several community index layouts are
    supported.
    """

    def __init__(self, repos=DANBOORU_INDEX_REPOS):
        self.repos = list(repos)
        self._pf = None
        self._cols = None
        self._cache: OrderedDict[int, tuple[int, int, int] | None] = OrderedDict()
        self._cache_max = 65536
        # Whole-row-group column arrays kept in memory (each RG ~450k rows):
        # random sample ids hit the same RG many times, so a lookup after the
        # first one is a pure numpy search with no network I/O.
        self._rg_cache: OrderedDict[int, tuple] = OrderedDict()
        self._rg_cache_max = 8
        # Concatenated whole-index arrays once fully preloaded (sorted by id):
        # (~30s once, ~200 MB) then every id lookup is a pure numpy search.
        self._all = None
        self._all_ready = threading.Event()
        self._lock = threading.Lock()
        self._error = None

    def warm(self):
        self.warm_full()

    def warm_full(self):
        """Preload the complete offset index into numpy arrays (background)."""
        try:
            t0 = time.time()
            pf, cols = self._open()
            import numpy as np
            md = pf.metadata
            id_parts, shard_parts, off_parts, size_parts = [], [], [], []
            for rg in range(md.num_row_groups):
                ids, shard, off, size = self._load_rg_arrays(pf, rg, cols)
                id_parts.append(ids)
                shard_parts.append(shard)
                off_parts.append(off)
                size_parts.append(size)
                if rg and rg % 4 == 0:
                    print(f'[booru-live] danbooru offset index: {rg}/{md.num_row_groups} '
                          f'({time.time() - t0:.0f}s)', flush=True)
            ids = np.concatenate(id_parts)
            shard = np.concatenate(shard_parts).astype(np.uint16, copy=False)
            off = np.concatenate(off_parts)
            size = np.concatenate(size_parts).astype(np.uint32, copy=False)
            if not bool(np.all(ids[1:] > ids[:-1])):
                order = np.argsort(ids, kind='stable')
                ids, shard, off, size = ids[order], shard[order], off[order], size[order]
            self._all = (ids, shard, off, size)
            self._all_ready.set()
            print(f'[booru-live] danbooru offset index ready: {len(ids)} ids, '
                  f'{time.time() - t0:.1f}s', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'[booru-live] danbooru offset index warm failed: {type(e).__name__}: {e}', flush=True)

    def _load_rg_arrays(self, pf, idx: int, cols: dict):
        import numpy as np
        tbl = pf.read_row_group(idx, columns=list(cols.values()))
        ids = np.asarray(tbl.column(cols['id']).to_pylist(), dtype=np.uint32)
        shard = np.asarray(tbl.column(cols['shard']).to_pylist(), dtype=np.int32)
        off = np.asarray(tbl.column(cols['offset']).to_pylist(), dtype=np.int64)
        size = np.asarray(tbl.column(cols['size']).to_pylist(), dtype=np.int64)
        return ids, shard, off, size

    def wait_full(self, timeout: float = 120.0) -> bool:
        return self._all_ready.wait(timeout)

    def _open(self):
        if self._pf is not None:
            return self._pf, self._cols
        if self._error is not None:
            # Retry after a cooldown so a transient mirror hiccup does not
            # permanently disable the fast lookup path.
            if getattr(self, '_error_at', 0) and time.monotonic() - self._error_at < 60:
                raise self._error
            self._error = None
        last = None
        for repo, fname, cols in self.repos:
            url = f'{MIRROR}/datasets/{repo}/resolve/main/{fname}'
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(_HTTPRange(url))
                names = set(pf.schema_arrow.names)
                if not all(c in names for c in cols.values()):
                    raise IOError(f'{repo}/{fname}: unexpected columns {sorted(names)}')
                self._pf, self._cols = pf, cols
                self._meta = pf.metadata
                return pf, cols
            except Exception as e:  # noqa: BLE001
                last = e
                print(f'[booru-live] danbooru offset index unavailable from {repo}: '
                      f'{type(e).__name__}: {e}; trying next', flush=True)
        self._error = last or IOError('no danbooru offset index configured')
        self._error_at = time.monotonic()
        raise self._error

    def _load_rg(self, pf, idx: int, cols: dict):
        cached = self._rg_cache.get(idx)
        if cached is not None:
            self._rg_cache.move_to_end(idx)
            return cached
        entry = self._load_rg_arrays(pf, idx, cols)
        self._rg_cache[idx] = entry
        while len(self._rg_cache) > self._rg_cache_max:
            self._rg_cache.popitem(last=False)
        return entry

    def lookup(self, image_id: int) -> tuple[int, int, int] | None:
        with self._lock:
            key = int(image_id)
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if self._all is not None:
                import numpy as np
                ids, shard, off, size = self._all
                pos = int(np.searchsorted(ids, key))
                if pos < len(ids) and int(ids[pos]) == key:
                    hit = (int(shard[pos]), int(off[pos]), int(size[pos]))
                else:
                    hit = None
                self._remember(key, hit)
                return hit
            pf, cols = self._open()
            md = pf.metadata
            idcol = cols['id']
            # locate the row group whose [min,max] range contains the id
            col_idx = int(pf.schema_arrow.names.index(idcol))
            idx = self._find_rg(md, col_idx, key)
            if idx is None:
                self._remember(key, None)
                return None
            try:
                import numpy as np
                ids, shard, off, size = self._load_rg(pf, idx, cols)
                pos = int(np.searchsorted(ids, key))
                if pos < len(ids) and int(ids[pos]) == key:
                    hit = (int(shard[pos]), int(off[pos]), int(size[pos]))
                else:
                    hit = None
            except Exception as e:  # noqa: BLE001
                print(f'[booru-live] offset index row group {idx} read failed: {e}', flush=True)
                self._remember(key, None)
                return None
            self._remember(key, hit)
            return hit

    def _remember(self, key, value):
        self._cache[key] = value
        while len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)

    @staticmethod
    def _find_rg(md, col_idx, key):
        try:
            lo, hi = 0, md.num_row_groups - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                st = md.row_group(mid).column(col_idx).statistics
                if st is None or st.min is None or st.max is None:
                    return None
                if key < st.min:
                    hi = mid - 1
                elif key > st.max:
                    lo = mid + 1
                else:
                    return mid
        except Exception:  # noqa: BLE001
            return None
        return None


class _GelbooruTarOffsets:
    """Derive gelbooru tar member offsets from metadata (no tar scanning).

    Official gelbooru2026 tars (original/data-NNNN.tar) contain one directory
    entry ``NNNN/`` (a single 512-byte header) followed by ``NNNN/<id>.webp``
    members sorted by ascending id, each padded to 512-byte blocks.  The
    metadata parquet has (image_id, file_size) for every member, so the byte
    offset of any id can be computed with a plan: offset depends only on the
    sizes of the ids before it in the same shard.  We read the two small
    columns (about 30 MB compressed for 3.78M rows) once and keep compact
    numpy arrays per shard.  Verified against real tar headers/bytes.
    """

    def __init__(self, parquet_url_fn):
        self._url_fn = parquet_url_fn
        self._per: dict[int, tuple] | None = None
        self._error = None
        self._error_at = 0.0
        self._lock = threading.Lock()
        self._ready = threading.Event()

    def start(self):
        t = threading.Thread(target=self._load, daemon=True, name='booru-gelbooru-offsets')
        t.start()

    def wait(self, timeout=None):
        return self._ready.wait(timeout)

    def _load(self):
        try:
            import numpy as np
            import pyarrow.parquet as pq
            t0 = time.time()
            pf = pq.ParquetFile(_HTTPRange(self._url_fn()))
            md = pf.metadata
            ids_parts = []
            sizes_parts = []
            for rg in range(md.num_row_groups):
                t = pf.read_row_group(rg, columns=['image_id', 'file_size'])
                ids_parts.append(np.asarray(t.column(0).to_pylist(), dtype=np.int64))
                sizes_parts.append(np.asarray(t.column(1).to_pylist(), dtype=np.int64))
                if rg and rg % 20 == 0:
                    print(f'[booru-live] gelbooru offset map: row group {rg}/{md.num_row_groups} '
                          f'({time.time() - t0:.0f}s)', flush=True)
            ids = np.concatenate(ids_parts)
            sizes = np.concatenate(sizes_parts)
            per = {}
            for b in range(1000):
                mask = (ids % 1000) == b
                if not mask.any():
                    continue
                sid = ids[mask]
                ssz = sizes[mask]
                order = np.argsort(sid, kind='stable')
                sid = sid[order]
                ssz = ssz[order]
                pad = ((ssz + 511) // 512) * 512
                # header positions: first member header starts after the dir header (512)
                head_pos = 512 + np.concatenate((np.zeros(1, dtype=np.int64),
                                                 np.cumsum(512 + pad[:-1], dtype=np.int64)))
                off = head_pos + 512
                per[b] = (sid, off, ssz)
            self._per = per
            print(f'[booru-live] gelbooru offset map ready: {len(ids)} ids, '
                  f'{time.time() - t0:.1f}s', flush=True)
        except Exception as e:  # noqa: BLE001
            self._error = e
            self._error_at = time.monotonic()
            print(f'[booru-live] gelbooru offset map failed: {type(e).__name__}: {e}', flush=True)
        finally:
            self._ready.set()

    def lookup(self, image_id: int):
        """Return (shard, data_offset, size) or None if the id is unknown."""
        if self._per is None:
            # Several prefetch workers may look up concurrently while the
            # background load is still running / failed: single-flight the
            # retry instead of running _load() several times in parallel.
            with self._lock:
                if self._per is None:
                    if self._error is None or time.monotonic() - self._error_at >= 60:
                        if self._error is not None:
                            self._error = None
                            self._ready.clear()
                            self._load()
                    self._ready.wait(180)
        per = self._per
        if per is None:
            raise IOError(f'gelbooru offset map unavailable: {self._error}')
        import numpy as np
        b = image_id % 1000
        ent = per.get(b)
        if ent is None:
            return None
        sid, off, ssz = ent
        i = int(np.searchsorted(sid, image_id))
        if i >= len(sid) or int(sid[i]) != image_id:
            return None
        return b, int(off[i]), int(ssz[i])


def build_tar_member_index(url: str) -> dict[str, tuple[int, int]]:
    """Read only tar headers (random access over HTTP Range) -> {basename: (offset, size)}."""
    index: dict[str, tuple[int, int]] = {}
    f = _HTTPRange(url)
    with tarfile.open(fileobj=f, mode='r:') as tf:
        for m in tf:
            if not m.isfile():
                continue
            base = m.name.rsplit('/', 1)[-1]
            index[base] = (int(m.offset_data), int(m.size))
    return index


class BooruLiveSource(SampleSource):
    """Virtual SampleSource over booru tar shards + essence-2026 NL captions.

    Mixing (deterministic, per-index, independent of call order/caching):
      - nl_ratio (default 0.35): exactly floor((k+1)*r)-floor(k*r) of virtual
        positions are natural-language captions from essence-2026.
      - nl_e621_ratio (default 0.15): within NL positions, exactly this
        fraction come from e621/furry essence entries (json['source']).
    """

    name = 'booru_live'

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.sources = list(config.get('sources', ['danbooru2026', 'gelbooru2026']))
        self.data_source = str(config.get('data_source', 'hf')).lower()
        buckets = config.get('buckets', {'sfw': 1000000, 'nsfw': 0})
        self.max_samples = int(config.get('max_samples', 100000))
        self.max_side = int(config.get('max_side', 1024))
        self.seed = int(config.get('seed', 42))
        self.caption_prefix = str(config.get('caption_prefix', ''))
        self.include_essence = bool(config.get('include_essence', True))
        self.nl_ratio = max(0.0, min(1.0, float(config.get('nl_ratio', 0.35))))
        self.nl_e621_ratio = max(0.0, min(1.0, float(config.get('nl_e621_ratio', 0.15))))
        self._index = _Index(self.sources, buckets,
                             caption_cache_rgs=int(config.get('caption_cache_rgs', 4)),
                             data_source=self.data_source)
        self._index.start()
        self._cache: OrderedDict[int, Sample] = OrderedDict()
        self._sample_cache_size = int(config.get('sample_cache_size', 200000))
        # requests.Session is NOT thread-safe: give each prefetch thread its own.
        self._session = _session()
        self._session_local = threading.local()
        self._state_lock = threading.Lock()
        self._tar_indexes: OrderedDict[str, dict[str, tuple[int, int]]] = OrderedDict()
        self._tar_index_max = int(config.get('tar_index_cache', 64))
        self._essence_meta: OrderedDict[tuple[int, str], tuple[str, bool, str]] = OrderedDict()
        self._essence_meta_max = int(config.get('essence_meta_cache', 65536))
        self._essence_blobs: OrderedDict[tuple[int, str], bytes] = OrderedDict()
        self._essence_blob_max = int(config.get('essence_blob_cache', 16))
        # Fast direct-read paths (no tar scanning):
        self._danbooru_tar_index = _DanbooruTarIndex()
        # Scanning a remote tar header-by-header takes minutes per shard, so
        # the legacy fallback is opt-in only (debugging/old mirrors).
        self._allow_tar_scan = bool(config.get('allow_tar_scan', False))
        self._essence_meta_rows = None   # list[dict] loaded lazily in thread
        self._essence_meta_lock = threading.Lock()
        self._essence_by_key: dict = {}
        self._essence_sorted_keys = []
        self._essence_idx_ready = threading.Event()
        self._essence_idx_err = None
        self._gelbooru_offsets = _GelbooruTarOffsets(
            lambda: self._index.url('gelbooru2026_parquet', data_source=self.data_source))
        self._background_started = False
        self._dan_index_ready = threading.Event()

    def _http(self) -> requests.Session:
        """Per-thread requests.Session (Session is not safe for concurrent use)."""
        s = getattr(self._session_local, 'session', None)
        if s is None:
            s = _session()
            self._session_local.session = s
        return s

    def _start_background(self):
        """Start index warm-up threads once (also called by warmup()/first get()).

        Kept out of __init__ so constructing the source (e.g. in offline unit
        tests or when probing configs) performs no network I/O by itself.
        Thread-safe: prefetch workers call get() concurrently.
        """
        with self._state_lock:
            if self._background_started:
                return
            self._background_started = True
        if 'gelbooru2026' in self.sources:
            self._gelbooru_offsets.start()
        if 'danbooru2026' in self.sources:
            def _warm():
                try:
                    self._danbooru_tar_index.warm()
                finally:
                    self._dan_index_ready.set()
            threading.Thread(target=_warm, daemon=True, name='booru-dan-index-warm').start()
        else:
            self._dan_index_ready.set()

    def __len__(self) -> int:
        return self.max_samples

    def __iter__(self):
        for i in range(self.max_samples):
            yield self.get(i)

    def _wait_index(self, timeout: float = 60.0):
        if not self._index.wait_ready(timeout=min(timeout, 5.0)):
            print('[booru-live] waiting for parquet index...', flush=True)
            self._index.wait_ready(timeout=timeout)

    def warmup(self, max_samples: int = 256):
        """Wait for the metadata index only; never downloads images.

        ``max_samples`` is accepted for compatibility; opening media during
        warmup would defeat the lazy design.
        """
        self._start_background()
        self._wait_index(timeout=120.0)
        # Wait for the full danbooru offset map so every sample can skip the
        # slow tar-scanning fallback (one-time ~35s; runs in background while
        # the parquet index is being scanned).
        if 'danbooru2026' in self.sources:
            self._dan_index_ready.wait(timeout=120.0)
        if 'gelbooru2026' in self.sources:
            # Deriving gelbooru offsets needs the whole metadata (image_id,
            # file_size) once (~1-2 min, background); wait so the first sample
            # can use direct Range reads instead of waiting mid-step.
            if not self._gelbooru_offsets.wait(timeout=1.0):
                print('[booru-live] waiting for gelbooru offset map (one-time, ~1-2 min)...',
                      flush=True)
                self._gelbooru_offsets.wait(timeout=300.0)

    def peek(self, index: int):
        """Cheap dimension probe: return cached Sample, else None (unknown dims)."""
        with self._state_lock:
            s = self._cache.get(index)
            if s is not None:
                self._cache.move_to_end(index)
            return s

    def _cache_put(self, index: int, sample: Sample):
        with self._state_lock:
            self._cache[index] = sample
            self._cache.move_to_end(index)
            while len(self._cache) > self._sample_cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _nl_flags(index: int, nl_ratio: float, e621_ratio: float) -> tuple[bool, bool]:
        """Deterministic (use_nl, use_e621) for a virtual index."""
        use_nl = math.floor((index + 1) * nl_ratio) > math.floor(index * nl_ratio)
        if not use_nl:
            return False, False
        ordinal = math.floor((index + 1) * nl_ratio) - 1
        use_e621 = (math.floor((ordinal + 1) * e621_ratio)
                    > math.floor(ordinal * e621_ratio))
        return True, use_e621

    def _is_indexed(self, src: str, iid: int):
        """Whether *iid* has a fast image lookup: True/False/None(unknown)."""
        if src == 'danbooru2026':
            if self._danbooru_tar_index._all is None:
                return None  # full index still loading: don't block sampling on it
            try:
                return self._danbooru_tar_index.lookup(iid) is not None
            except Exception:  # noqa: BLE001
                return None
        if src == 'gelbooru2026':
            try:
                if not self._gelbooru_offsets._ready.is_set():
                    return None  # map still loading: don't block sampling on it
                return self._gelbooru_offsets.lookup(iid) is not None
            except Exception:  # noqa: BLE001
                return None
        return None

    def get(self, index: int) -> Sample:
        """Resolve a virtual index to a concrete (source, shard, id) + caption."""
        self._start_background()
        self._wait_index()
        with self._state_lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache.move_to_end(index)
                return cached
        use_nl, use_e621 = self._nl_flags(index, self.nl_ratio, self.nl_e621_ratio)
        if use_nl and self.include_essence:
            sample = self._essence_sample(index, use_e621)
            if sample is not None:
                self._cache_put(index, sample)
                return sample
        with self._index._lock:
            # Keep references: copying millions of ids for every sample would
            # be extremely slow (and allocate hundreds of MB per __getitem__).
            pools = [v for v in self._index._by_bucket.values() if v]
        if not pools:
            raise RuntimeError(f'[booru-live] index has no entries; errors={self._index._errors}')
        iid = None
        caption = None
        src = rating = None
        # ~7% of danbooru metadata ids have no member in the published tars.
        # Pick candidates until we find one that has both a caption and an
        # image index entry; otherwise open_media would have to scan a tar.
        #
        # Caption reads come from remote parquet row groups over HTTP Range.
        # A single transient network failure used to make all 16 candidate
        # captions come back None and raised "no captioned, indexed sample",
        # killing a multi-hour run.  Retry a few rounds with fresh candidates
        # (and the caption reader itself retries inside _fetch_captions).
        last_errors: list[str] = []
        rounds = 3
        for rnd in range(rounds):
            for k in range(16):
                rng = random.Random(self.seed + index if k == 0 else self.seed + index * 31 + k)
                pool = rng.choice(pools)
                cand = pool[random.Random(self.seed + index * 17 + k + rnd * 97).randrange(len(pool))]
                try:
                    ent = self._index._entries.get(cand)
                    if ent is None:
                        continue
                    csrc, _, crating, _rg = ent
                    if self._is_indexed(csrc, cand) is False:
                        continue
                    cap = self._index.caption(cand, self.caption_prefix)
                    if cap is None:
                        continue
                except Exception as e:  # noqa: BLE001 - one bad candidate must not kill the run
                    last_errors.append(f'{type(e).__name__}: {e}')
                    continue
                iid, caption, src, rating = cand, cap, csrc, crating
                break
            if iid is not None:
                break
            if rnd + 1 < rounds:
                time.sleep(2.0)
        if iid is None:
            errs = (list(self._index._errors[-3:]) + last_errors[-3:])
            raise RuntimeError(
                f'[booru-live] no captioned, indexed sample found for virtual index {index} '
                f'after {rounds} rounds; errors={errs}')
        ref = f'booru://{src}/{iid % 1000:04d}/{iid}.webp'
        sample = Sample(ref=ref, caption=caption, width=0, height=0, frames=1,
                        meta={'source': src, 'id': iid, 'rating': rating})
        self._cache_put(index, sample)
        return sample

    # ------------------------------------------------------------------ HTTP helpers
    def _essence_shard_url(self, shard: int) -> str:
        return f'{MIRROR}/datasets/{ESSENCE_REPO}/resolve/main/train-{shard:06d}.tar'

    # ------------------------------------------------------------------ essence metadata
    def _essence_meta_urls(self):
        base = f'{MIRROR}/datasets/{ESSENCE_META_REPO}/resolve/main/data'
        return [f'{base}/danbooru.parquet', f'{base}/e621.parquet']

    def _load_essence_meta(self, timeout: float = 120.0):
        """Load the two small essence metadata parquet files (no tar, no image).

        Returns a list of dict rows (md5, image_path, source, rating, caption,
        caption_bucket, tags, shard, ...).  Both files are ~26/34 MB.
        """
        if self._essence_meta_rows is not None:
            return self._essence_meta_rows
        with self._essence_meta_lock:
            if self._essence_meta_rows is not None:
                return self._essence_meta_rows
            import pyarrow.parquet as pq
            rows: list[dict[str, Any]] = []
            for url in self._essence_meta_urls():
                pf = pq.ParquetFile(_HTTPRange(url))
                tbl = pf.read(columns=['md5', 'image_path', 'source', 'rating',
                                       'caption', 'caption_bucket', 'tags', 'shard',
                                       'trigger_tag', 'image_width', 'image_height'])
                rows.extend(tbl.to_pylist())
            # Keep deterministic order (md5, then shard) and de-duplicate.
            seen = set()
            uniq = []
            for r in sorted(rows, key=lambda r: (str(r.get('md5', '')), str(r.get('shard', '')))):
                md5 = str(r.get('md5', '')).strip().lower()
                if not md5 or md5 in seen:
                    continue
                seen.add(md5)
                r['md5'] = md5
                uniq.append(r)
            self._essence_meta_rows = uniq
            self._essence_idx_ready.set()
            print(f'[booru-live] essence metadata loaded: {len(uniq)} samples', flush=True)
            return uniq

    def _essence_direct_image_url(self, row: dict[str, Any]) -> str:
        """Direct per-file URL of an essence image (Clybius mirror).

        Layout: <md5[:2]>/<md5[2:4]>/<image_path>' (image_path is
        '<md5[:2]>/<md5>.<ext>' in the RicemanT metadata parquet).
        """
        md5 = str(row.get('md5', '')).strip().lower()
        img_path = str(row.get('image_path', '') or '').lstrip('/')
        if not img_path:
            img_path = f'{md5[:2]}/{md5}.png'
        base = img_path.rsplit('/', 1)[-1]
        return (f'{MIRROR}/datasets/{ESSENCE_IMAGES_REPO}/resolve/main/'
                f'{md5[:2]}/{md5[2:4]}/{base}')

    def _essence_sources(self):
        """Return rows split by source: {'danbooru': [...], 'e621': [...]}."""
        rows = self._load_essence_meta()
        by_src: dict[str, list[dict[str, Any]]] = {'danbooru': [], 'e621': []}
        for r in rows:
            src = str(r.get('source', '')).lower()
            key = 'e621' if ('e621' in src or 'furry' in src) else 'danbooru'
            by_src.setdefault(key, []).append(r)
        return by_src

    def _tar_index(self, url: str) -> dict[str, tuple[int, int]]:
        with self._state_lock:
            idx = self._tar_indexes.get(url)
            if idx is not None:
                self._tar_indexes.move_to_end(url)
                return idx
        idx = build_tar_member_index(url)
        with self._state_lock:
            self._tar_indexes[url] = idx
            while len(self._tar_indexes) > self._tar_index_max:
                self._tar_indexes.popitem(last=False)
        return idx

    def _read_member(self, url: str, offset: int, size: int) -> bytes:
        f = _HTTPRange(url)
        f.seek(offset)
        data = f.read(size)
        if len(data) != size:
            raise IOError(f'short read {len(data)}/{size} from {url}@{offset}')
        return data

    def _http_range_bytes(self, url: str, offset: int, size: int) -> bytes:
        """Fetch exactly [offset, offset+size) bytes with one HTTP Range GET.

        Avoids opening _HTTPRange (which does a HEAD on the whole multi-GB
        file) for every single image.  Retries transient errors.
        """
        last = None
        for attempt in range(5):
            try:
                r = self._http().get(url, headers={'Range': f'bytes={offset}-{offset + size - 1}'},
                                     timeout=180)
                if r.status_code == 206:
                    data = r.content
                elif r.status_code == 200:
                    data = r.content[offset:offset + size]
                elif r.status_code == 416:
                    raise IOError(f'416 for {url}@{offset}+{size}')
                else:
                    last = IOError(f'GET range {url} -> {r.status_code}')
                    if r.status_code not in (408, 425, 429, 500, 502, 503, 504):
                        raise last
                    time.sleep(min(8, 2 ** attempt))
                    continue
                if len(data) != size:
                    last = IOError(f'short read {len(data)}/{size} from {url}@{offset}')
                    time.sleep(min(8, 2 ** attempt))
                    continue
                return data
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(min(8, 2 ** attempt))
        raise IOError(str(last))

    def _fetch_essence_image_url(self, url: str) -> bytes:
        """GET a single per-file essence image (retries transient failures)."""
        last = None
        for attempt in range(4):
            try:
                r = self._http().get(url, timeout=180)
                if r.status_code == 200:
                    return r.content
                if r.status_code not in (408, 425, 429, 500, 502, 503, 504):
                    raise IOError(f'GET {url} -> {r.status_code}')
                last = IOError(f'GET {url} -> {r.status_code}')
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(min(10, 2 ** attempt))
        raise IOError(str(last))

    def _tar_lookup(self, url: str, names: list[str]) -> tuple[str, int, int] | None:
        """Find a member by exact basename list; builds the shard index once."""
        try:
            idx = self._tar_index(url)
            for n in names:
                if n in idx:
                    off, size = idx[n]
                    return n, off, size
            return None
        except Exception as e:  # noqa: BLE001
            print(f'[booru-live] tar index failed for {url}: {type(e).__name__}: {e}; '
                  f'falling back to sequential scan', flush=True)
            return None

    # ------------------------------------------------------------------ essence
    def _essence_triple(self, shard: int, want_stem: str | None = None,
                        include_img: bool = False):
        """Yield (stem, {'json','txt','img'?}) for essence samples of a shard.

        Preferred path: read the essence *metadata* parquet (no tar, no image)
        and, when ``include_img`` is requested, fetch the single image from
        the per-file mirror (Clybius/booru-essence-images).  Falls back to the
        legacy tar-index path only if the metadata cannot be loaded.
        """
        try:
            rows = self._load_essence_meta()
        except Exception as e:  # noqa: BLE001
            print(f'[booru-live] essence metadata unavailable: {type(e).__name__}: {e}; '
                  f'falling back to tar index', flush=True)
            rows = None
        if rows is not None:
            src_shard = f'train-{shard:06d}.tar'
            for r in rows:
                if str(r.get('shard', '')) != src_shard:
                    continue
                md5 = str(r.get('md5', ''))
                if want_stem and md5 != want_stem:
                    continue
                j = {'source': r.get('source', ''), 'rating': r.get('rating', 's'),
                     'tags': r.get('tags', ''), 'caption': r.get('caption', ''),
                     'image_width': r.get('image_width'), 'image_height': r.get('image_height'),
                     'shard': src_shard, 'md5': md5}
                d: dict[str, Any] = {'json': j, 'txt': r.get('caption', '') or ''}
                if include_img:
                    with self._state_lock:
                        raw = self._essence_blobs.pop((shard, md5), None)
                    if raw is None:
                        try:
                            raw = self._fetch_essence_image_url(self._essence_direct_image_url(r))
                        except Exception as e:  # noqa: BLE001
                            print(f'[booru-live] essence image fetch failed for {md5}: '
                                  f'{type(e).__name__}: {str(e)[:80]}', flush=True)
                            raw = None
                    if raw is not None:
                        d['img'] = raw
                yield md5, d
            return
        # Legacy fallback: tar-index path (slow; only used if metadata down).
        url = self._essence_shard_url(shard)
        try:
            idx = self._tar_index(url)
        except Exception as e:  # noqa: BLE001
            print(f'[booru-live] essence shard {shard} index failed: {type(e).__name__}: {e}; '
                  f'falling back to stream scan', flush=True)
            idx = None
        if idx is not None:
            stems = {}
            for base in idx:
                if '.' not in base:
                    continue
                stem, ext = base.rsplit('.', 1)
                ext = ext.lower()
                if ext in ('png', 'jpg', 'jpeg', 'webp', 'json', 'txt'):
                    stems.setdefault(stem, {})[ext] = base
            selected = [want_stem] if want_stem else sorted(stems.keys())
            for stem in selected:
                files = stems.get(stem)
                if not files or not any(e in files for e in ('png', 'jpg', 'jpeg', 'webp')):
                    continue
                d = {}
                for ext in ('json', 'txt'):
                    base = files.get(ext)
                    if base is None:
                        continue
                    off, size = idx[base]
                    try:
                        raw = self._read_member(url, off, size)
                    except Exception:  # noqa: BLE001
                        continue
                    if ext == 'json':
                        try:
                            d['json'] = _json.loads(raw.decode('utf-8', 'ignore'))
                        except Exception:  # noqa: BLE001
                            pass
                    else:
                        d['txt'] = raw.decode('utf-8', 'ignore')
                if not d.get('json') and not d.get('txt'):
                    continue
                if include_img:
                    for ext in ('png', 'jpg', 'jpeg', 'webp'):
                        base = files.get(ext)
                        if base is not None:
                            off, size = idx[base]
                            try:
                                d['img'] = self._read_member(url, off, size)
                                break
                            except Exception:  # noqa: BLE001
                                pass
                yield stem, d
            return
        pending: dict[str, dict] = {}
        with tarfile.open(fileobj=_range_stream(url), mode='r|') as tf:
            for m in tf:
                if not m.isfile():
                    continue
                name = m.name.rsplit('/', 1)[-1]
                stem, ext = name.rsplit('.', 1) if '.' in name else (name, '')
                ext = ext.lower()
                if want_stem and stem != want_stem:
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                raw = f.read()
                if ext in ('png', 'jpg', 'jpeg', 'webp'):
                    if include_img:
                        pending.setdefault(stem, {})['img'] = raw
                elif ext == 'json':
                    try:
                        pending.setdefault(stem, {})['json'] = _json.loads(raw.decode('utf-8', 'ignore'))
                    except Exception:
                        pass
                elif ext == 'txt':
                    pending.setdefault(stem, {})['txt'] = raw.decode('utf-8', 'ignore')
                d = pending.get(stem)
                if d and (d.get('json') or d.get('txt')):
                    pending.pop(stem)
                    yield stem, d

    def _essence_sample(self, index: int, use_e621: bool | None = None) -> Sample | None:
        """Pick an essence entry for virtual *index*, enforcing nl_e621_ratio."""
        if use_e621 is None:
            _, use_e621 = self._nl_flags(index, self.nl_ratio, self.nl_e621_ratio)
        for attempt in range(ESSENCE_SHARDS):
            shard = (index * 7 + attempt) % ESSENCE_SHARDS
            try:
                for stem, d in self._essence_triple(shard):
                    j = d.get('json') or {}
                    source = str(j.get('source', '')).lower()
                    is_e621 = ('e621' in source or 'furry' in source)
                    if use_e621 != is_e621:
                        continue
                    caption = (d.get('txt') or j.get('caption') or '').strip()
                    if not caption:
                        continue
                    rating = str(j.get('rating', 's')).lower()
                    if rating in ('e', 'q', 'explicit', 'questionable'):
                        caption = 'nsfw, ' + caption
                    else:
                        caption = 'safe, ' + caption
                    ref = f'booru://essence/{shard:06d}/{stem}.png'
                    if d.get('img') is not None:
                        # Only fake/mocked triples provide this; keep bounded.
                        with self._state_lock:
                            self._essence_blobs[(shard, stem)] = d['img']
                            while len(self._essence_blobs) > self._essence_blob_max:
                                self._essence_blobs.popitem(last=False)
                    return Sample(ref=ref, caption=self.caption_prefix + caption,
                                  width=0, height=0, frames=1,
                                  meta={'source': 'essence', 'shard': shard, 'stem': stem,
                                        'e621': is_e621})
            except Exception as e:  # noqa: BLE001
                print(f'[booru-live] essence shard {shard} failed: {type(e).__name__}: {str(e)[:80]}', flush=True)
        return None

    # ------------------------------------------------------------------ media
    def _decode(self, raw: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(raw))
        img.load()
        if max(img.size) > self.max_side:
            scale = self.max_side / max(img.size)
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                             Image.Resampling.LANCZOS)
        return img.convert('RGB')

    def open_media(self, ref: str):
        """Fetch one image referenced by ``ref`` (direct offset lookup + Range).

        Fast path (no tar header scanning):
          * danbooru2026: id -> (tar, offset, size) via the community offset
            index, then a single Range GET of the member's bytes.
          * gelbooru2026: id -> (shard, offset, size) derived from metadata
            (file sizes + ascending-id member order), then one Range GET.
          * essence: caption/meta from the parquet, image from the per-file
            Clybius mirror.
        The old tar-index/sequential fallback is only used if a fast path is
        unavailable.
        """
        if not ref.startswith('booru://'):
            raise ValueError(f'bad booru ref: {ref}')
        parts = ref[len('booru://'):].split('/')
        if len(parts) != 3:
            raise ValueError(f'bad booru ref: {ref}')
        src, shard_s, name = parts[0], int(parts[1]), parts[2]
        if src == 'essence':
            stem = name.rsplit('.', 1)[0]
            with self._state_lock:
                raw = self._essence_blobs.pop((shard_s, stem), None)
            if raw is None:
                for _, d in self._essence_triple(shard_s, want_stem=stem, include_img=True):
                    raw = d.get('img')
                    break
            if raw is None:
                raise FileNotFoundError(f'{ref} not found in essence shard {shard_s}')
            return self._decode(raw)

        iid = int(name.rsplit('.', 1)[0])

        # --- fast path 1: danbooru community tar offset index ---
        if src == 'danbooru2026':
            try:
                hit = self._danbooru_tar_index.lookup(iid)
                if hit is not None:
                    tar_no, off, size = hit
                    url = self._index.url('danbooru_tar', shard=tar_no, data_source=self.data_source)
                    return self._decode(self._http_range_bytes(url, off, size))
            except Exception as e:  # noqa: BLE001
                print(f'[booru-live] danbooru fast lookup failed for id {iid}: '
                      f'{type(e).__name__}: {str(e)[:100]}; falling back to tar scan', flush=True)

        # --- fast path 2: gelbooru offsets derived from metadata ---
        if src == 'gelbooru2026':
            try:
                hit = self._gelbooru_offsets.lookup(iid)
                if hit is not None:
                    gshard, off, size = hit
                    url = self._index.url('gelbooru_tar', shard=gshard, data_source=self.data_source)
                    return self._decode(self._http_range_bytes(url, off, size))
            except Exception as e:  # noqa: BLE001
                print(f'[booru-live] gelbooru fast lookup failed for id {iid}: '
                      f'{type(e).__name__}: {str(e)[:100]}; falling back to tar scan', flush=True)

        # --- legacy fallback: scanning a multi-GB tar header by header over
        # HTTP takes minutes per shard.  It is opt-in only; by default fail
        # loudly instead of silently burning tens of minutes per sample.
        if not self._allow_tar_scan:
            raise FileNotFoundError(
                f'{ref}: no direct image lookup for {src} id {iid} '
                f'(danbooru index miss or gelbooru offset map unavailable). '
                f'Set allow_tar_scan = true in [source] to enable the slow tar scan fallback.')
        url = self._index.url(f'{src}_tar', shard=shard_s, data_source=self.data_source)
        candidates = [name, f'{iid}.webp', f'{iid}.jpg', f'{iid}.jpeg', f'{iid}.png']
        try:
            idx = self._tar_index(url)
        except Exception as e:  # noqa: BLE001
            print(f'[booru-live] tar index failed for {url}: {type(e).__name__}: {e}; '
                  f'falling back to sequential scan', flush=True)
            idx = None
        if idx is not None:
            for cand in candidates:
                hit = idx.get(cand)
                if hit is not None:
                    off, size = hit
                    return self._decode(self._read_member(url, off, size))
            raise FileNotFoundError(f'{ref} not found in {url}')
        with tarfile.open(fileobj=_range_stream(url), mode='r|') as tf:
            for m in tf:
                if not m.isfile():
                    continue
                mname = m.name.rsplit('/', 1)[-1]
                if mname != name and mname.rsplit('.', 1)[0] != str(iid):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    break
                return self._decode(f.read())
        raise FileNotFoundError(f'{ref} not found in {url}')


def build_source(config: dict[str, Any]) -> SampleSource:
    return BooruLiveSource(config)


register_source('booru_live', build_source)
