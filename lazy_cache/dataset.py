"""Lazy Form-B dataset for diffusion-pipe.

Instead of ``DatasetManager.cache()`` precomputing and writing every latent /
text embedding up front, ``LazyLRUDataset``:

  1. Builds a lightweight in-memory index of samples from a ``SampleSource``
     (default: local ``image + .txt`` directory, or a streaming plugin).
  2. Assigns samples to AR / size buckets using upstream's bucket geometry
     (sources that do not expose cheap dimensions are spread deterministically
     across the configured buckets; media is resized/cropped to the bucket).
  3. Registers ``LazyCache`` instances (latents, text embeddings) backed by a
     bounded on-disk LRU whose budget is shared across latents + embeddings.
  4. Encodes VAE / text-encoder inputs **on demand in the current process**
     through ``DatasetManager._handle_task`` when an item is requested.

Because the lazy dataloader runs with ``num_dataloader_workers=0``, item
requests happen in the training process itself; tasks are therefore executed
synchronously (no background queue / no cross-process Pipe wait).  Each
pipeline-parallel stage that pulls data computes only the samples it needs.

Hook into upstream with ``--lazy_cache`` (see ``train.py``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
from collections import deque
from inspect import signature
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

from utils.dataset import (
    Dataset,
    shuffle_with_seed,
    seed_from_hash,
    dedup_and_sort,
)
from utils.common import round_to_nearest_multiple
from .cache import LazyCache
from .source import Sample, SampleSource, get_source


class _LocalPipe:
    """In-process stand-in for a one-way Pipe used by DatasetManager tasks."""

    def __init__(self):
        self.value = None

    def send(self, value):
        self.value = value

    def recv(self):
        return self.value


def _sample_size(source: SampleSource, sample: Sample, round_to_multiple: int):
    if sample.width and sample.height:
        w, h, frames = sample.width, sample.height, sample.frames
    else:
        media = source.open_media(sample.ref)
        w, h = media.size
        frames = getattr(media, 'n_frames', 1)
        if frames > 1:
            raise NotImplementedError('lazy_cache: video sources must provide width/height/frames in Sample')
    w = round_to_nearest_multiple(w, round_to_multiple)
    h = round_to_nearest_multiple(h, round_to_multiple)
    return w, h, frames


def _to_rgb_with_white_bg(pil_img: Image.Image) -> Image.Image:
    """Same RGBA handling as models.base.convert_crop_and_resize."""
    if pil_img.mode not in ['RGB', 'RGBA'] and 'transparency' in pil_img.info:
        pil_img = pil_img.convert('RGBA')
    if pil_img.mode == 'RGBA':
        canvas = Image.new('RGBA', pil_img.size, (255, 255, 255, 255))
        canvas.alpha_composite(pil_img)
        pil_img = canvas.convert('RGB')
    else:
        pil_img = pil_img.convert('RGB')
    return pil_img


class _LazySampleAccess:
    """Adapter converting a ``SampleSource`` media item into upstream VAE input.

    Mirrors upstream ``PreprocessMediaFile`` for images:
      * RGBA composited on white, converted to RGB;
      * center-crop to cover the target bucket size (``ImageOps.fit``);
      * values in ``[0, 1]`` (model VAE callbacks expect [0,1] and scale internally);
      * shape ``(3, H, W)``, or ``(3, 1, H, W)`` for video-capable pipelines
        (a single image is one frame), matching what upstream stacks into a batch.

    Masks / control files / audio are not supported by lazy sources.
    """

    def __init__(self, source: SampleSource, support_video: bool = False,
                 round_height: int = 16, round_width: int = 16):
        self.source = source
        self.support_video = support_video
        self.round_height = max(1, int(round_height))
        self.round_width = max(1, int(round_width))

    def __call__(self, spec, mask_filepath=None, size_bucket=None):
        if spec[0] is not None:
            raise NotImplementedError('lazy_cache: tar-based image specs are not supported')
        if mask_filepath:
            raise NotImplementedError('lazy_cache: mask files are not supported')
        media = self.source.open_media(spec[1])
        if not isinstance(media, Image.Image):
            if isinstance(media, (bytes, bytearray)):
                media = Image.open(__import__('io').BytesIO(media))
            else:
                media = Image.fromarray(np.asarray(media))
        pil_img = _to_rgb_with_white_bg(media)
        if size_bucket is not None:
            if len(size_bucket) == 4:
                _, bucket_w, bucket_h, bucket_frames = size_bucket
            else:
                bucket_w, bucket_h, bucket_frames = size_bucket
            if int(bucket_frames) > 1:
                raise NotImplementedError('lazy_cache: video samples are not supported yet')
        else:
            bucket_w, bucket_h = pil_img.size
        resize_wh = (
            max(self.round_width, round_to_nearest_multiple(bucket_w, self.round_width)),
            max(self.round_height, round_to_nearest_multiple(bucket_h, self.round_height)),
        )
        cropped = ImageOps.fit(pil_img, resize_wh)
        import torchvision.transforms.functional as TF
        tensor = TF.to_tensor(cropped)  # (3, h, w) in [0, 1]
        if self.support_video:
            tensor = tensor.unsqueeze(1)  # (3, 1, h, w)
        return [(tensor, None, None)]


class LazySizeBucketDataset:
    """One size bucket backed by ``LazyCache`` instead of a precomputed cache."""

    def __init__(self, sample_ids: list[int], eager_samples: dict[int, Sample],
                 size_bucket, source: SampleSource, directory_config: dict, manager,
                 num_text_encoders: int, vae_supports_audio: bool = False,
                 access: _LazySampleAccess | None = None,
                 latent_cache: LazyCache | None = None,
                 text_embedding_caches: list[LazyCache] | None = None,
                 prefetch_semaphore: threading.Semaphore | None = None):
        self.sample_ids = [int(i) for i in sample_ids]
        self.eager_samples = eager_samples
        self.size_bucket = size_bucket
        self.source = source
        self.directory_config = directory_config
        self.manager = manager
        self.num_text_encoders = num_text_encoders
        self.vae_supports_audio = vae_supports_audio
        self.access = access or _LazySampleAccess(source)
        self.num_repeats = int(directory_config.get('num_repeats', 1))
        if self.num_repeats <= 0:
            raise ValueError(f'num_repeats must be > 0, was {self.num_repeats}')
        self.shuffle_skip = max(int(directory_config.get('cache_shuffle_num', 0)), 1)
        self.path = Path(directory_config['path'])
        self.captions_dict = None
        self.uncond_text_embeddings = []
        self.text_embedding_datasets = []
        self.latent_cache = latent_cache
        self.text_embedding_caches = list(text_embedding_caches or [])
        # --- asynchronous data fetching + CPU preprocessing -----------------
        # ``prefetch_samples`` = how many upcoming samples (per bucket) are
        # kept ready by background worker threads.  Workers only do network
        # I/O (caption + image) and PIL/torchvision CPU preprocessing; VAE /
        # text-encoder GPU work stays on the training thread, which is the
        # thread that owns the DeepSpeed model state.
        self.prefetch_samples = max(0, int(directory_config.get('prefetch_samples', 0) or 0))
        # global concurrency cap (shared across all buckets of a LazyLRUDataset)
        self.prefetch_workers = max(1, int(directory_config.get('prefetch_workers', 2) or 2))
        self._pf_sem = prefetch_semaphore
        self._pf_cond = threading.Condition()
        self._pf_pending: deque[int] = deque()          # queued sample ids
        self._pf_pending_set: set[int] = set()
        self._pf_busy: set[int] = set()                 # workers preparing these
        self._pf_ready: dict[int, tuple] = {}            # sid -> (Sample, CPU tensor)
        self._pf_failed: dict[int, BaseException] = {}
        self._pf_stop = False
        self._pf_threads: list[threading.Thread] = []
        self._pf_hits = 0
        self._pf_misses = 0
        self.build_iteration_order()

    # ------------------------------------------------------------ prefetching
    def prefetch_start(self) -> None:
        """Start background download/preprocess workers (idempotent)."""
        if self.prefetch_samples <= 0 or self._pf_threads:
            return
        # At most a few workers per bucket; the shared semaphore caps the
        # total number of simultaneous HTTP downloads across all buckets.
        n_threads = min(self.prefetch_workers, self.prefetch_samples)
        for w in range(n_threads):
            t = threading.Thread(target=self._pf_loop, daemon=True,
                                 name=f'lazy-prefetch-{w}')
            t.start()
            self._pf_threads.append(t)
        # Pre-fill the look-ahead window before the first __getitem__.
        self._pf_fill(-1)

    def prefetch_stop(self) -> None:
        with self._pf_cond:
            self._pf_stop = True
            self._pf_cond.notify_all()

    def _pf_loop(self) -> None:
        while True:
            with self._pf_cond:
                while not self._pf_pending and not self._pf_stop:
                    self._pf_cond.wait(timeout=0.5)
                if self._pf_stop:
                    return
                sid = self._pf_pending.popleft()
                self._pf_pending_set.discard(sid)
                self._pf_busy.add(sid)
            tensor = None
            ready_sample = None
            try:
                if self._pf_sem is not None:
                    self._pf_sem.acquire()
                try:
                    lst = self.latent_cache
                    contains = getattr(lst, 'contains', None) if lst is not None else None
                    if not (callable(contains) and contains(sid)):
                        sample = self._get_sample(sid)
                        spec = (None, sample.ref)
                        if not (callable(contains) and contains(sid)):
                            tensor = self.access(spec, None, self.size_bucket)[0][0]
                            ready_sample = sample
                finally:
                    if self._pf_sem is not None:
                        self._pf_sem.release()
            except Exception as e:  # noqa: BLE001 - prefetch must never kill training
                with self._pf_cond:
                    self._pf_busy.discard(sid)
                    self._pf_failed[sid] = e
                    self._pf_cond.notify_all()
                if not isinstance(e, (OSError, IOError)):
                    print(f'[lazy-prefetch] sample {sid} failed: {type(e).__name__}: {e}',
                          flush=True)
                continue
            with self._pf_cond:
                self._pf_busy.discard(sid)
                if tensor is not None:
                    # Keep the exact Sample (ref + caption) that was
                    # downloaded with this tensor: the main thread must not
                    # re-resolve the source (which could return a different
                    # sample on transient errors / cache churn).
                    self._pf_ready[sid] = (ready_sample, tensor)
                self._pf_cond.notify_all()

    def _pf_fill(self, raw_idx: int) -> None:
        """Schedule look-ahead samples for background download/preprocessing."""
        if self.prefetch_samples <= 0 or not self._pf_threads:
            return
        order = self.iteration_order
        n = len(order)
        total = int(n * self.num_repeats)
        end = min(total, int(raw_idx) + 1 + self.prefetch_samples)
        sids: list[int] = []
        seen: set[int] = set()
        for p in range(int(raw_idx) + 1, end):
            sid = order[p % n][0]
            if sid not in seen:
                seen.add(sid)
                sids.append(sid)
        if not sids:
            return
        with self._pf_cond:
            known = set(self._pf_ready) | self._pf_pending_set | self._pf_busy | set(self._pf_failed)
            todo = [s for s in sids if s not in known]
        if not todo:
            return
        lst = self.latent_cache
        contains = getattr(lst, 'contains', None) if lst is not None else None
        if callable(contains):
            # Cache probe outside _pf_cond: get_or_compute holds the cache lock
            # while calling compute_fn, which must never wait for _pf_cond.
            todo = [s for s in todo if not contains(s)]
        if not todo:
            return
        with self._pf_cond:
            for sid in todo:
                if (sid in self._pf_pending_set or sid in self._pf_busy
                        or sid in self._pf_ready or sid in self._pf_failed):
                    continue
                self._pf_pending.append(sid)
                self._pf_pending_set.add(sid)
            self._pf_cond.notify_all()

    def _pf_take(self, sample_id: int):
        """Get the prefetched (Sample, CPU tensor) for the sample the main
        thread needs, or None on a miss.

        Must be called *without* the LazyCache lock held (the worker may need
        it for the cache probe).  Waits for an in-flight worker that started
        earlier instead of downloading the same image twice.
        """
        with self._pf_cond:
            if sample_id in self._pf_busy and not self._pf_stop:
                # Worker already started on this sample; wait for it.
                while sample_id in self._pf_busy and not self._pf_stop:
                    self._pf_cond.wait(timeout=1.0)
            if sample_id in self._pf_pending_set:
                self._pf_pending_set.discard(sample_id)
                try:
                    self._pf_pending.remove(sample_id)
                except ValueError:
                    pass
            ready = self._pf_ready.pop(sample_id, None)
            failed = self._pf_failed.pop(sample_id, None)
            self._pf_cond.notify_all()
        if ready is not None:
            self._pf_hits += 1
            return ready
        self._pf_misses += 1
        if failed is not None:
            print(f'[lazy-prefetch] sample {sample_id} prefetch failed '
                  f'({type(failed).__name__}: {failed}); retrying synchronously', flush=True)
        return None

    def _get_sample(self, sample_id: int) -> Sample:
        if sample_id in self.eager_samples:
            return self.eager_samples[sample_id]
        return self.source.get(sample_id)

    def build_iteration_order(self):
        order = list(range(len(self.sample_ids)))
        shuffle_with_seed(order, seed_from_hash(self.size_bucket))
        # entries: (global sample id, caption_number)
        self.iteration_order = [(self.sample_ids[p], 0) for p in order]

    def cache_latents(self, *args, **kwargs):
        pass  # lazy: nothing to precompute

    def cache_text_embeddings(self, *args, **kwargs):
        pass  # lazy: nothing to precompute

    def add_text_embedding_dataset(self, te_dataset):
        self.text_embedding_datasets.append(te_dataset)

    def __len__(self):
        return int(len(self.iteration_order) * self.num_repeats)

    def _service(self, task):
        """Run one VAE/TE task synchronously in the current process."""
        pipe = _LocalPipe()
        task = tuple(task) + (pipe,)
        self.manager._handle_task(task)
        return pipe.value

    def __getitem__(self, idx):
        raw_idx = int(idx)
        idx = raw_idx % len(self.iteration_order)
        sample_id, caption_number = self.iteration_order[idx]
        # Queue downloads for the next samples, then (if a worker already has
        # this sample) collect its CPU tensor before entering the cache lock.
        self._pf_fill(raw_idx)
        prefetched = self._pf_take(sample_id) if self._pf_threads else None
        if prefetched is not None:
            sample, tensor = prefetched
        else:
            sample, tensor = self._get_sample(sample_id), None
        caption = sample.caption or ''
        spec = (None, sample.ref)

        # 1) VAE latent: compute on demand in the training process.
        def _compute_latent(_idx):
            t = tensor
            if t is None:
                t = self.access(spec, None, self.size_bucket)[0][0]
            audio_list = [None] if self.vae_supports_audio else None
            return self._service([0, t.unsqueeze(0).contiguous(), None, audio_list])

        result = self.latent_cache.get_or_compute(sample_id, compute_fn=_compute_latent)
        ret = {k: (v[0] if torch.is_tensor(v) and v.shape[0] == 1 else v) for k, v in result.items()}
        ret.setdefault('mask', None)

        # 2) Text embeddings (one per text encoder), also computed lazily.
        for te_idx in range(self.num_text_encoders):
            emb = self.text_embedding_caches[te_idx].get_or_compute(
                sample_id,
                compute_fn=lambda _idx, tie=te_idx, cap=caption: self._compute_text_embedding(tie, cap),
            )
            ret.update(emb)

        ret['caption'] = caption
        return ret

    def _compute_text_embedding(self, te_idx: int, caption: str):
        result = self._service([te_idx + 1, [caption], [False], None])
        return {k: (v[0] if torch.is_tensor(v) and v.shape[0] == 1 else v) for k, v in result.items()}


class LazyLRUDataset(Dataset):
    """Drop-in ``Dataset`` replacement with bounded lazy LRU caching.

    ``dataset.toml`` extra keys (inside ``[lazy_cache]``):
        max_size_gb          TOTAL on-disk LRU budget for latents + all text
                             embeddings (default 5.0; <= 0 needs ``max_items``)
        max_items            optional total item cap across all cache kinds
        cache_dir            LRU directory (default ``<directory.path>/lazy_cache``)
        eviction_batch       how many items to evict per SQLite batch (default 16)
        warmup_samples       passed to source.warmup() if present
        name                 optional cache namespace tag (default derived from
                             the source + directory config, so train and eval
                             datasets never share keys)

    ``[source]`` selects a ``SampleSource``; omit it to use the local directory
    layout.
    """

    is_lazy = True

    def __init__(self, dataset_config, model, skip_dataset_validation=False):
        super(Dataset, self).__init__()
        self.dataset_config = dataset_config
        _lazy_cfg = dataset_config.get('lazy_cache', {})
        # Same defaults as upstream DirectoryDataset._set_defaults().
        for directory_config in dataset_config['directory']:
            directory_config.setdefault('prefetch_samples', int(_lazy_cfg.get('prefetch_samples', 0) or 0))
            directory_config.setdefault('prefetch_workers', int(_lazy_cfg.get('prefetch_workers', 2) or 2))
            directory_config.setdefault('shuffle_metadata', True)
            directory_config.setdefault('shuffle_tags', False)
            directory_config.setdefault('caption_prefix', '')
            directory_config.setdefault('cache_shuffle_delimiter', ', ')
            directory_config.setdefault('num_repeats', 1)
            directory_config.setdefault('enable_ar_bucket',
                                        dataset_config.get('enable_ar_bucket', False))
        self.model = model
        self.model_name = model.name
        self.post_init_called = False
        self.eval_quantile = None
        self.lazy_config = dataset_config.get('lazy_cache', {})
        self.cache_dir = Path(self.lazy_config.get('cache_dir', dataset_config['directory'][0]['path'])) / 'lazy_cache' / self.model_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_gb = float(self.lazy_config.get('max_size_gb', 5.0))
        self.max_items = self.lazy_config.get('max_items', None)
        self.eviction_batch = int(self.lazy_config.get('eviction_batch', 16))
        source_config = dataset_config.get('source', {'plugin': 'local', 'path': dataset_config['directory'][0]['path']})
        self.source = get_source(source_config)
        self.lazy_queue = None
        self.text_encoders = model.get_text_encoders()
        self.num_text_encoders = len(self.text_encoders)
        self.call_vae_fn = model.get_call_vae_fn(model.get_vae())
        self.vae_supports_audio = 'audio' in signature(self.call_vae_fn).parameters
        self.call_text_encoder_fns = [model.get_call_text_encoder_fn(te) for te in self.text_encoders]
        self.te_fn_requires_control_file = [len(signature(fn).parameters) == 3 for fn in self.call_text_encoder_fns]

        # Input preprocessing: mirror the model's own PreprocessMediaFile settings
        # (video-capable pipelines expect a frame dimension; RGBA/center-crop too).
        pp = None
        get_pp = getattr(model, 'get_preprocess_media_file_fn', None)
        if callable(get_pp):
            try:
                pp = get_pp()
            except Exception:  # noqa: BLE001 - model without usable preprocessor -> image defaults
                pp = None
        default_round = int(getattr(model, 'pixels_round_to_multiple', 16) or 16)
        self.access = _LazySampleAccess(
            self.source,
            support_video=bool(getattr(pp, 'support_video', False)),
            round_height=int(getattr(pp, 'round_height', default_round) or default_round),
            round_width=int(getattr(pp, 'round_width', default_round) or default_round),
        )

        # Cache namespaces: one namespace per dataset identity + model so
        # train/eval (or differently-configured) datasets sharing cache_dir
        # never collide.  Includes the model name because latent layouts differ.
        tag = self.lazy_config.get('name')
        if not tag:
            ident = json.dumps({'model': self.model_name,
                                'source': source_config,
                                'directory': dataset_config.get('directory', [])},
                               sort_keys=True, default=str)
            tag = hashlib.md5(ident.encode('utf-8')).hexdigest()[:10]
        self.cache_namespace = str(tag)
        self.latent_cache = LazyCache(
            self.cache_dir,
            max_size_gb=self.max_size_gb,
            max_items=self.max_items,
            namespace=f'{self.cache_namespace}:latents',
            eviction_batch=self.eviction_batch,
        )
        self.text_embedding_caches = [
            LazyCache(
                self.cache_dir,
                max_size_gb=self.max_size_gb,
                max_items=self.max_items,
                namespace=f'{self.cache_namespace}:te_{i + 1}',
                eviction_batch=self.eviction_batch,
            )
            for i in range(self.num_text_encoders)
        ]
        self.directory_datasets = []  # compat with upstream hooks
        self.size_bucket_datasets = []
        self._pf_semaphore = None
        self._bound = False

    def bind_queue(self, manager_queue=None):
        """Called by ``DatasetManager.cache(lazy=True)``.

        Lazy mode executes tasks synchronously through ``self.manager`` so the
        ``manager_queue`` argument is accepted only for compatibility and is
        intentionally unused.  Idempotent.
        """
        self.lazy_queue = None
        if self._bound:
            return
        if getattr(self, 'manager', None) is None:
            raise RuntimeError('LazyLRUDataset requires .manager (DatasetManager) before bind_queue')
        warmup = getattr(self.source, 'warmup', None)
        if warmup is not None:
            warmup(int(self.dataset_config.get('lazy_cache', {}).get('warmup_samples', 128)))
        self._bucket_samples(self.manager)
        for sbd in self.size_bucket_datasets:
            sbd.prefetch_start()
        self._bound = True

    @staticmethod
    def _bucket_geometry(w: int, h: int, frames: int, ars, resolutions,
                         round_to_multiple: int, argmin: int | None = None):
        log_ars = np.log(ars)
        res_areas = np.array([r * r for r in resolutions], dtype=np.float64)
        if w and h and w > 0 and h > 0:
            ar_idx = int(np.argmin(np.abs(log_ars - math.log(w / h))))
            area_idx = int(np.argmin(np.abs(res_areas - w * h)))
        else:
            # Dimensions unknown: pick (AR, resolution) deterministically from
            # the configured grid by index (media is cropped to the bucket).
            slot = int(argmin or 0)
            ar_idx = slot % len(ars)
            area_idx = (slot // len(ars)) % len(resolutions)
        size = int(resolutions[area_idx])
        ar = float(ars[ar_idx])
        area = size * size * ar
        w = math.sqrt(area)
        h = area / max(w, 1.0)
        bucket_w = max(round_to_multiple, int(round_to_nearest_multiple(w, round_to_multiple)))
        bucket_h = max(round_to_multiple, int(round_to_nearest_multiple(h, round_to_multiple)))
        return (round(ar, 3), bucket_w, bucket_h, int(frames) if frames else 1)

    def _bucket_samples(self, manager):
        dir_cfg = self.dataset_config['directory'][0]
        ds_cfg = self.dataset_config
        enable_ar_bucket = dir_cfg.get('enable_ar_bucket', ds_cfg.get('enable_ar_bucket', False))
        round_to_multiple = int(self.model.pixels_round_to_multiple or 16)
        resolutions = dedup_and_sort(dir_cfg.get('resolutions', ds_cfg.get('resolutions', [512])))
        if enable_ar_bucket:
            min_ar = dir_cfg.get('min_ar', ds_cfg.get('min_ar', 0.5))
            max_ar = dir_cfg.get('max_ar', ds_cfg.get('max_ar', 2.0))
            num_ar = dir_cfg.get('num_ar_buckets', ds_cfg.get('num_ar_buckets', 7))
            ars = dedup_and_sort(np.geomspace(min_ar, max_ar, num=num_ar))
        else:
            ars = np.array([1.0])

        # by_bucket: bucket -> (ids, eager sample dict)
        by_bucket: dict[tuple, tuple[list[int], dict[int, Sample]]] = {}
        peek = getattr(self.source, 'peek', None)
        n = len(self.source)
        for i in range(n):
            sample = None
            if callable(peek):
                try:
                    sample = peek(i)
                except Exception:  # noqa: BLE001 - unknown dims -> deterministic slot
                    sample = None
            w = h = 0
            frames = 1
            if sample is not None:
                if sample.width and sample.height:
                    w, h, frames = int(sample.width), int(sample.height), int(sample.frames or 1)
                elif not callable(peek):
                    w, h, frames = _sample_size(self.source, sample, round_to_multiple)
            if frames > 1:
                raise NotImplementedError('lazy_cache: video sources are not supported yet')
            bucket = self._bucket_geometry(w, h, frames, ars, resolutions, round_to_multiple,
                                           argmin=(i if not (w and h) else None))
            ids, eager = by_bucket.setdefault(bucket, ([], {}))
            ids.append(i)
            if sample is not None:
                eager[i] = sample

        self.size_bucket_datasets = []
        pf_workers = max(1, int(self.lazy_config.get('prefetch_workers', 2) or 2))
        pf_samples = max(0, int(self.lazy_config.get('prefetch_samples', 0) or 0))
        if pf_samples > 0:
            self._pf_semaphore = threading.Semaphore(pf_workers)
        for bucket in sorted(by_bucket.keys(), key=str):
            ids, eager = by_bucket[bucket]
            sbd = LazySizeBucketDataset(
                ids, eager, bucket, self.source, dir_cfg, manager,
                self.num_text_encoders, self.vae_supports_audio, access=self.access,
                latent_cache=self.latent_cache,
                text_embedding_caches=self.text_embedding_caches,
                prefetch_semaphore=self._pf_semaphore,
            )
            self.size_bucket_datasets.append(sbd)
        if not self.size_bucket_datasets:
            raise RuntimeError('Lazy source produced no samples')

    def post_init(self, data_parallel_rank, data_parallel_world_size, per_device_batch_size: dict,
                  gradient_accumulation_steps, per_device_batch_size_image: dict):
        class _Holder:
            def get_size_bucket_datasets(_):
                return self.size_bucket_datasets

        self.directory_datasets = [_Holder()]
        Dataset.post_init(self, data_parallel_rank, data_parallel_world_size,
                           per_device_batch_size, gradient_accumulation_steps,
                           per_device_batch_size_image)

    def prefetch_stop(self):
        for sbd in self.size_bucket_datasets:
            sbd.prefetch_stop()

    def cache_metadata(self, *args, **kwargs):
        pass

    def cache_latents(self, *args, **kwargs):
        pass

    def cache_text_embeddings(self, *args, **kwargs):
        pass
