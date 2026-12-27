"""Lazy Form-B dataset for diffusion-pipe.

Instead of ``DatasetManager.cache()`` precomputing and writing every latent /
text embedding up front, ``LazyLRUDataset``:

  1. Builds a lightweight in-memory index of samples from a ``SampleSource``
     (default: local ``image + .txt`` directory, or a streaming plugin).
  2. Assigns samples to AR / size buckets using upstream's bucket geometry.
  3. Registers two ``LazyCache`` instances (latents, text embeddings) backed by
     a bounded on-disk LRU.
  4. Uses ``DatasetManager``'s own ``_handle_task`` queue protocol to run VAE /
     text-encoder inference **on demand** when a bucket item is requested, so
     GPU model execution stays in the main process and works with DeepSpeed /
     pipeline parallelism.

Hook into upstream with ``--lazy_cache`` (see ``train.py``) or by calling
``LazyLRUDataset.from_config(dataset_config, model)`` directly.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import sys
from collections import defaultdict
from inspect import signature
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

from utils.dataset import (
    Dataset,
    SizeBucketDataset,
    ConcatenatedBatchedDataset,
    shuffle_with_seed,
    seed_from_hash,
    dedup_and_sort,
)
from utils.common import round_to_nearest_multiple
from .cache import LazyCache
from .source import Sample, SampleSource, get_source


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


class _LazySampleAccess:
    """Adapter exposing a SampleSource to upstream PreprocessMediaFile."""

    def __init__(self, source: SampleSource):
        self.source = source

    def __call__(self, spec, mask_filepath, size_bucket=None):
        # spec = (None, sample.ref) -- open_media returns a PIL image.
        pil_img = self.source.open_media(spec[1])
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        width, height = pil_img.size
        if size_bucket is not None:
            if len(size_bucket) == 4:
                _, bucket_w, bucket_h, _ = size_bucket
            else:
                bucket_w, bucket_h, _ = size_bucket
        else:
            bucket_w, bucket_h = width, height
        resize_wh = (
            round_to_nearest_multiple(bucket_w, 32),
            round_to_nearest_multiple(bucket_h, 32),
        )
        if pil_img.size != resize_wh:
            pil_img = pil_img.resize(resize_wh, Image.Resampling.LANCZOS)
        import torchvision.transforms.functional as TF

        tensor = (TF.to_tensor(pil_img) * 2 - 1).unsqueeze(0)  # (1, 3, h, w), [-1, 1]
        return [(tensor, None, None)]


from PIL import Image  # noqa: E402  (used in _LazySampleAccess)


class LazySizeBucketDataset:
    """One size bucket backed by a LazyCache instead of a precomputed cache."""

    def __init__(self, samples: list[Sample], size_bucket, source: SampleSource,
                 directory_config: dict, cache_base: Path, manager_queue,
                 num_text_encoders: int, vae_supports_audio: bool = False):
        self.samples = samples
        self.size_bucket = size_bucket
        self.source = source
        self.directory_config = directory_config
        self.cache_base = cache_base
        self.queue = manager_queue
        self.num_text_encoders = num_text_encoders
        self.vae_supports_audio = vae_supports_audio
        self.num_repeats = int(directory_config.get('num_repeats', 1))
        self.shuffle_skip = max(int(directory_config.get('cache_shuffle_num', 0)), 1)
        self.path = Path(directory_config['path'])
        self.captions_dict = None
        self.uncond_text_embeddings = []
        self.text_embedding_datasets = []
        self.build_iteration_order()

    def build_iteration_order(self):
        captions = [s.caption for s in self.samples]
        order = list(range(len(self.samples)))
        shuffle_with_seed(order, seed_from_hash(self.size_bucket))
        # iteration_order entries mimic upstream: (image_spec, latents_idx, caption, caption_number)
        # image_spec is (None, sample.ref); latents_idx == sample index in self.samples.
        self.iteration_order = [
            ((None, self.samples[i].ref), i, captions[i], 0) for i in order
        ]

    def cache_latents(self, *args, **kwargs):
        pass  # lazy: nothing to precompute

    def cache_text_embeddings(self, *args, **kwargs):
        pass  # lazy: nothing to precompute

    def add_text_embedding_dataset(self, te_dataset):
        self.text_embedding_datasets.append(te_dataset)

    def __len__(self):
        return int(len(self.iteration_order) * self.num_repeats)

    def __getitem__(self, idx):
        def _pipe():
            try:
                import multiprocess.connection as mp_conn
                return mp_conn.Pipe(duplex=False)
            except ImportError:
                from multiprocessing import Pipe as mp_pipe
                return mp_pipe(duplex=False)

        idx = idx % len(self.iteration_order)
        entry = self.iteration_order[idx]
        sample_idx = entry[1]
        caption = entry[2]
        spec = (None, self.source.get(sample_idx).ref)
        is_video = False

        # 1) VAE latent: reuse DatasetManager's GPU task loop via a Pipe.
        def _compute_latent(_idx):
            parent_conn, child_conn = _pipe()
            tensor, _, _ = _LazySampleAccess(self.source)(spec, None, self.size_bucket)[0]
            task = [0, tensor.unsqueeze(0), None, child_conn]
            if self.vae_supports_audio:
                task.insert(3, [])
            self.queue.put(tuple(task))
            return parent_conn.recv()

        # Cache stores the CPU tensors exactly as returned by the GPU worker.
        result = self.latent_cache.get_or_compute(sample_idx, compute_fn=_compute_latent)
        ret = {k: (v[0] if torch.is_tensor(v) and v.shape[0] == 1 else v) for k, v in result.items()}
        ret.setdefault('mask', None)

        # 2) Text embeddings (one per text encoder), also lazily computed.
        for te_idx in range(self.num_text_encoders):
            emb = self.text_embedding_caches[te_idx].get_or_compute(
                sample_idx,
                compute_fn=lambda _idx, tie=te_idx, cap=caption: self._compute_text_embedding(tie, cap, is_video),
            )
            ret.update(emb)

        ret['caption'] = caption
        return ret

    def _compute_text_embedding(self, te_idx: int, caption: str, is_video: bool):
        from multiprocessing import Pipe as mp_pipe

        parent_conn, child_conn = mp_pipe(duplex=False)
        self.queue.put((te_idx + 1, [caption], [is_video], None, child_conn))
        result = parent_conn.recv()
        return {k: (v[0] if torch.is_tensor(v) and v.shape[0] == 1 else v) for k, v in result.items()}


class LazyLRUDataset(Dataset):
    """Drop-in ``Dataset`` replacement with bounded lazy LRU caching.

    ``dataset.toml`` extra keys (inside ``[lazy_cache]``):
        max_size_gb          total on-disk LRU budget (default 5.0)
        max_items            optional item cap
        cache_dir            LRU directory (default ``<directory.path>/lazy_cache``)
        eviction_batch       how many items to evict at once (default 16)

    ``[source]`` selects a ``SampleSource``; omit it to use the local directory
    layout.  The ``LazyLRUDataset`` must be paired with ``DatasetManager.cache``
    running in lazy mode (enabled by ``--lazy_cache``), which keeps the VAE /
    text encoders loaded and services on-demand tasks from the main process.
    """

    is_lazy = True

    def __init__(self, dataset_config, model, skip_dataset_validation=False):
        # Bypass Dataset.__init__ (which expects upstream DirectoryDataset).
        import torch.nn as nn  # noqa: F401
        super(Dataset, self).__init__()
        self.dataset_config = dataset_config
        # Normalize directory config so shared helpers (e.g. caption shuffling)
        # see the same defaults as upstream DirectoryDataset._set_defaults().
        for directory_config in dataset_config['directory']:
            directory_config.setdefault('shuffle_metadata', False)
            directory_config.setdefault('shuffle_tags', False)
            directory_config.setdefault('caption_prefix', '')
            directory_config.setdefault('cache_shuffle_delimiter', ', ')
            directory_config.setdefault('num_repeats', 1)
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
        self.source = get_source(dataset_config.get('source', {'plugin': 'local', 'path': dataset_config['directory'][0]['path']}))
        self.lazy_queue = None
        self.text_encoders = model.get_text_encoders()
        self.num_text_encoders = len(self.text_encoders)
        self.call_vae_fn = model.get_call_vae_fn(model.get_vae())
        self.vae_supports_audio = 'audio' in signature(self.call_vae_fn).parameters
        self.call_text_encoder_fns = [model.get_call_text_encoder_fn(te) for te in self.text_encoders]
        self.te_fn_requires_control_file = [len(signature(fn).parameters) == 3 for fn in self.call_text_encoder_fns]
        self.submodels = [model.get_vae()] + list(self.text_encoders)
        self.latent_cache = LazyCache(
            self.cache_dir / 'latents',
            max_size_gb=self.max_size_gb,
            max_items=self.max_items,
            namespace='latents',
            eviction_batch=self.eviction_batch,
        )
        self.text_embedding_caches = [
            LazyCache(
                self.cache_dir / 'te',
                max_size_gb=self.max_size_gb,
                max_items=self.max_items,
                namespace=f'te_{i + 1}',
                eviction_batch=self.eviction_batch,
            )
            for i in range(self.num_text_encoders)
        ]
        self.directory_datasets = []  # compat with upstream hooks

    def bind_queue(self, manager_queue):
        """Called by DatasetManager.cache(lazy=True) to attach the GPU task queue."""
        self.lazy_queue = manager_queue
        warmup = getattr(self.source, 'warmup', None)
        if warmup is not None:
            warmup(int(self.dataset_config.get('lazy_cache', {}).get('warmup_samples', 128)))
        self._bucket_samples(self.manager)

    def _bucket_samples(self, manager):
        dir_cfg = self.dataset_config['directory'][0]
        ds_cfg = self.dataset_config
        enable_ar_bucket = dir_cfg.get('enable_ar_bucket', ds_cfg.get('enable_ar_bucket', False))
        round_to_multiple = self.model.pixels_round_to_multiple
        resolutions = dedup_and_sort(dir_cfg.get('resolutions', ds_cfg.get('resolutions', [512])))
        if enable_ar_bucket:
            min_ar = dir_cfg.get('min_ar', ds_cfg.get('min_ar', 0.5))
            max_ar = dir_cfg.get('max_ar', ds_cfg.get('max_ar', 2.0))
            num_ar = dir_cfg.get('num_ar_buckets', ds_cfg.get('num_ar_buckets', 7))
            ars = dedup_and_sort(np.geomspace(min_ar, max_ar, num=num_ar))
        else:
            ars = np.array([1.0])
        log_ars = np.log(ars)
        res_areas = np.array([r * r for r in resolutions])
        by_bucket = defaultdict(list)
        for i in range(len(self.source)):
            sample = self.source.get(i)
            w, h, frames = _sample_size(self.source, sample, round_to_multiple)
            log_ar = math.log(w / h)
            ar_idx = int(np.argmin(np.abs(log_ars - log_ar)))
            area_idx = int(np.argmin(np.abs(res_areas - w * h)))
            size = int(resolutions[area_idx])
            ar = float(ars[ar_idx])
            # upstream size_bucket = (ar, width, height, frames) for AR bucketing
            bucket_w = int(round_to_nearest_multiple(math.sqrt(area := size * size * ar), round_to_multiple))
            bucket_h = int(round_to_nearest_multiple(round(area / bucket_w), round_to_multiple))
            size_bucket = (round(ar, 3), bucket_w, bucket_h, frames)
            by_bucket[size_bucket].append(sample)

        self.size_bucket_datasets = []
        for bucket, samples in by_bucket.items():
            sbd = LazySizeBucketDataset(
                samples, bucket, self.source, dir_cfg, self.cache_dir / 'buckets',
                self.lazy_queue, self.num_text_encoders, self.vae_supports_audio,
            )
            sbd.latent_cache = self.latent_cache
            sbd.text_embedding_caches = self.text_embedding_caches
            self.size_bucket_datasets.append(sbd)
        if not self.size_bucket_datasets:
            raise RuntimeError('Lazy source produced no samples')

    def post_init(self, data_parallel_rank, data_parallel_world_size, per_device_batch_size: dict,
                  gradient_accumulation_steps, per_device_batch_size_image: dict):
        # Call the bucket-assembly portion of upstream Dataset.post_init by
        # temporarily providing directory_datasets with get_size_bucket_datasets().
        class _Holder:
            def get_size_bucket_datasets(_):
                return self.size_bucket_datasets

        self.directory_datasets = [_Holder()]
        Dataset.post_init(self, data_parallel_rank, data_parallel_world_size,
                           per_device_batch_size, gradient_accumulation_steps,
                           per_device_batch_size_image)
        if subsample_ratio := self.dataset_config.get('subsample_ratio', None):
            new_len = int(len(self) * subsample_ratio)
            self.iteration_order = self.iteration_order[:new_len]

    @torch.no_grad()
    def handle_lazy_task(self, task):
        """Connected to DatasetManager._handle_task in lazy mode."""
        id = task[0]
        submodel = self.submodels[id]
        if isinstance(submodel, torch.nn.Module):
            if next(submodel.parameters()).device.type != 'cuda':
                for i, m in enumerate(self.submodels):
                    if i != id:
                        m.to('cpu')
                submodel.to('cuda')
        else:
            submodel.load_model_if_needed()
        if id == 0:
            tensor, control_tensor, audio_list, pipe = task[1:]
            kwargs = {'audio': audio_list} if self.vae_supports_audio else {}
            results = self.call_vae_fn(tensor, control_tensor, **kwargs) if control_tensor is not None else self.call_vae_fn(tensor, **kwargs)
        else:
            caption, is_video, control_file, pipe = task[1:]
            args = [caption, is_video]
            if self.te_fn_requires_control_file[id - 1]:
                args.append(control_file)
            results = self.call_text_encoder_fns[id - 1](*args)
        cpu_results = {}
        for k, v in results.items():
            if isinstance(v, (list, tuple)):
                cpu_results[k] = [x.to('cpu') if torch.is_tensor(x) else x for x in v]
            else:
                cpu_results[k] = v.to('cpu')
        pipe.send(cpu_results)

    def cache_metadata(self, *args, **kwargs):
        pass

    def cache_latents(self, *args, **kwargs):
        pass

    def cache_text_embeddings(self, *args, **kwargs):
        pass
