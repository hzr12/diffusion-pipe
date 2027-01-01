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
        r = self.s.head(url, allow_redirects=True, timeout=60)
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
        ds = (data_source or self.data_source or 'hf').lower()
        kind = {'danbooru2026_parquet': 'danbooru_parquet',
                'gelbooru2026_parquet': 'gelbooru_parquet',
                'danbooru2026_tar': 'danbooru_tar',
                'gelbooru2026_tar': 'gelbooru_tar'}.get(kind, kind)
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

    def _scan(self, data_source: str = 'hf'):
        try:
            import pyarrow.parquet as pq
            for src in self.sources:
                url = self.url(f'{src}_parquet', data_source=data_source)
                idcol = 'id' if src == 'danbooru2026' else 'image_id'
                pf = pq.ParquetFile(_HTTPRange(url))
                for rg in range(pf.metadata.num_row_groups):
                    if all(self._counts[b] >= self.targets.get(b, 10**18) for b in ('sfw', 'nsfw')):
                        break
                    tbl = pf.read_row_group(rg, columns=[idcol, 'rating'])
                    ids = tbl.column(0).to_pylist()
                    ratings = tbl.column(1).to_pylist()
                    if src == 'gelbooru2026':
                        ratings = [r.get('rating') if isinstance(r, dict) else None for r in ratings]
                    with self._lock:
                        for iid, r in zip(ids, ratings):
                            b = _rating_bucket(r)
                            if b is None or self._counts[b] >= self.targets.get(b, 10**18):
                                continue
                            self._entries[int(iid)] = (src, b, r, rg)
                            self._by_bucket[b].append(int(iid))
                            self._counts[b] += 1
        except Exception as e:  # noqa: BLE001
            self._errors.append(f'{type(e).__name__}: {e}')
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
        key = (src, rg)
        with self._lock:
            mapping = self._rg_cache.get(key)
            if mapping is not None:
                self._rg_cache.move_to_end(key)
        if mapping is None:
            mapping = self._fetch_captions(src, rg)
            if mapping is None:
                return None
            with self._lock:
                self._rg_cache[key] = mapping
                while len(self._rg_cache) > self.caption_cache_rgs:
                    self._rg_cache.popitem(last=False)
        tags = mapping.get(image_id)
        if tags is None:
            return None
        tag_list = tags.split() if isinstance(tags, str) else (tags or [])
        if _has_minor_tag(tag_list):
            return None
        return caption_prefix + tags_to_caption(tag_list, rating)

    def _fetch_captions(self, src: str, rg: int) -> dict | None:
        try:
            import pyarrow.parquet as pq
            url = self.url(f'{src}_parquet')
            idcol = 'id' if src == 'danbooru2026' else 'image_id'
            tagcol = 'tag_string' if src == 'danbooru2026' else 'extra.tags'
            pf = pq.ParquetFile(_HTTPRange(url))
            tbl = pf.read_row_group(rg, columns=[idcol, tagcol])
            return {int(i): t for i, t in zip(tbl.column(0).to_pylist(), tbl.column(1).to_pylist())}
        except Exception as e:  # noqa: BLE001
            self._errors.append(f'caption rg{rg}: {type(e).__name__}: {e}')
            return None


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
        self._session = _session()
        self._tar_indexes: OrderedDict[str, dict[str, tuple[int, int]]] = OrderedDict()
        self._tar_index_max = int(config.get('tar_index_cache', 64))
        self._essence_meta: OrderedDict[tuple[int, str], tuple[str, bool, str]] = OrderedDict()
        self._essence_meta_max = int(config.get('essence_meta_cache', 65536))
        self._essence_blobs: OrderedDict[tuple[int, str], bytes] = OrderedDict()
        self._essence_blob_max = int(config.get('essence_blob_cache', 16))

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
        self._wait_index(timeout=120.0)

    def peek(self, index: int):
        """Cheap dimension probe: return cached Sample, else None (unknown dims)."""
        s = self._cache.get(index)
        if s is not None:
            self._cache.move_to_end(index)
        return s

    def _cache_put(self, index: int, sample: Sample):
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

    def get(self, index: int) -> Sample:
        """Resolve a virtual index to a concrete (source, shard, id) + caption."""
        self._wait_index()
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        use_nl, use_e621 = self._nl_flags(index, self.nl_ratio, self.nl_e621_ratio)
        if use_nl and self.include_essence:
            sample = self._essence_sample(index, use_e621)
            if sample is not None:
                self._cache_put(index, sample)
                return sample
        with self._index._lock:
            pools = [list(v) for v in self._index._by_bucket.values() if v]
        if not pools:
            raise RuntimeError(f'[booru-live] index has no entries; errors={self._index._errors}')
        pool = random.Random(self.seed + index).choice(pools)
        iid = pool[random.Random(self.seed + index).randrange(len(pool))]
        ent = self._index._entries.get(iid)
        if ent is None:
            raise RuntimeError(f'[booru-live] id {iid} vanished from index')
        src, _, rating, _rg = ent
        caption = self._index.caption(iid, self.caption_prefix)
        if caption is None:
            for k in range(8):
                alt = random.Random(self.seed + index * 31 + k).choice(pools)
                cand = alt[random.Random(self.seed + index * 17 + k).randrange(len(alt))]
                cap = self._index.caption(cand, self.caption_prefix)
                if cap is not None:
                    iid, caption = cand, cap
                    ent = self._index._entries[cand]
                    src, _, rating, _rg = ent
                    break
        if caption is None:
            caption = self.caption_prefix
        ref = f'booru://{src}/{iid % 1000:04d}/{iid}.webp'
        sample = Sample(ref=ref, caption=caption, width=0, height=0, frames=1,
                        meta={'source': src, 'id': iid, 'rating': rating})
        self._cache_put(index, sample)
        return sample

    # ------------------------------------------------------------------ HTTP helpers
    def _essence_shard_url(self, shard: int) -> str:
        return f'{MIRROR}/datasets/{ESSENCE_REPO}/resolve/main/train-{shard:06d}.tar'

    def _tar_index(self, url: str) -> dict[str, tuple[int, int]]:
        idx = self._tar_indexes.get(url)
        if idx is not None:
            self._tar_indexes.move_to_end(url)
            return idx
        idx = build_tar_member_index(url)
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
        """Yield complete (stem, {'json','txt','img'?}) triples of an essence shard.

        Uses the shard's tar member index so only the small json/txt files
        (and the image only when explicitly requested) are downloaded.
        Falls back to a sequential stream if the index cannot be built.
        """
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
                d: dict[str, Any] = {}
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

        # Fallback: sequential stream scan (downloads bodies until match).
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
        """Fetch one image referenced by ``ref`` (tar index + Range read)."""
        if not ref.startswith('booru://'):
            raise ValueError(f'bad booru ref: {ref}')
        parts = ref[len('booru://'):].split('/')
        if len(parts) != 3:
            raise ValueError(f'bad booru ref: {ref}')
        src, shard_s, name = parts[0], int(parts[1]), parts[2]
        if src == 'essence':
            stem = name.rsplit('.', 1)[0]
            raw = self._essence_blobs.pop((shard_s, stem), None)
            if raw is None:
                url = self._essence_shard_url(shard_s)
                for _, d in self._essence_triple(shard_s, want_stem=stem, include_img=True):
                    raw = d.get('img')
                    break
            if raw is None:
                raise FileNotFoundError(f'{ref} not found in essence shard {shard_s}')
            return self._decode(raw)

        iid = int(name.rsplit('.', 1)[0])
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
