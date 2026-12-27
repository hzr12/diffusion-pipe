"""CPU-only offline tests for the Form-B lazy LRU cache extension.

Uses stub modules for heavy CUDA dependencies (deepspeed, ComfyUI, etc.) so
the tests run anywhere with PyTorch + Pillow + numpy, without a GPU or models.
"""

import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _install_stubs():
    """Install minimal stubs for upstream modules imported by utils.dataset."""
    names = [
        'deepspeed', 'deepspeed.utils', 'deepspeed.utils.logging', 'deepspeed.comm',
        'deepspeed.comm.comm', 'datasets', 'datasets.fingerprint', 'multiprocess',
        'imageio', 'comfy_api', 'comfy_api.latest', 'comfy', 'comfy.model_management',
        'torchaudio', 'torchvision', 'torchvision.transforms',
        'torchvision.transforms.functional', 'diffusers', 'accelerate', 'peft',
        'safetensors', 'safetensors.torch', 'tqdm', 'comfy.utils', 'comfy.sd',
        'comfy.sd1_clip', 'utils.patches', 'utils.isolate_rng', 'utils.saver',
        'utils.pipeline', 'utils.unsloth_utils', 'wandb',
    ]
    for name in names:
        if name not in sys.modules:
            m = types.ModuleType(name)
            sys.modules[name] = m
    # Make packages
    for name in ['deepspeed', 'deepspeed.utils', 'deepspeed.comm', 'datasets',
                 'multiprocess', 'comfy_api', 'comfy', 'torchvision',
                 'torchvision.transforms', 'diffusers', 'accelerate', 'peft',
                 'safetensors', 'comfy.utils']:
        sys.modules[name].__path__ = []
    sys.modules['deepspeed.utils.logging'].logger = types.SimpleNamespace(warning=lambda *a, **k: None)
    sys.modules['deepspeed.comm'].get_world_group = lambda: None
    sys.modules['deepspeed.comm'].is_initialized = lambda: False
    sys.modules['deepspeed.comm.comm'].get_world_group = lambda: None
    sys.modules['deepspeed'].comm = sys.modules['deepspeed.comm']
    sys.modules['datasets'].fingerprint = sys.modules['datasets.fingerprint']
    sys.modules['datasets.fingerprint'].Hasher = types.SimpleNamespace(hash=lambda x: 'stub')
    sys.modules['datasets'].Dataset = types.SimpleNamespace(from_dict=lambda d: None, load_from_disk=lambda p: None)
    sys.modules['comfy_api.latest'].InputImpl = types.SimpleNamespace()
    sys.modules['comfy'].model_management = sys.modules['comfy.model_management']
    sys.modules['comfy.model_management'].in_training = True
    sys.modules['comfy.model_management'].EXTRA_RESERVED_VRAM = 0
    import torchvision.transforms.functional as TF
    TF.to_tensor = lambda img: torch.from_numpy(np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    sys.modules['safetensors'].safe_open = lambda *a, **k: None
    sys.modules['deepspeed.comm.comm'].get_rank = lambda: 0
    sys.modules['imageio'].config = types.SimpleNamespace(
        video_extensions=[types.SimpleNamespace(extension='.mp4')]
    )
    sys.modules['torch'].optim = sys.modules['torch'].optim if hasattr(sys.modules['torch'], 'optim') else types.SimpleNamespace()


def _load_package():
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    _install_stubs()
    from lazy_cache.cache import LazyCache
    from lazy_cache.source import Sample, SampleSource, register_source, get_source
    from lazy_cache.dataset import LazyLRUDataset, _sample_size
    return LazyCache, Sample, SampleSource, register_source, get_source, LazyLRUDataset, _sample_size


def test_lazy_cache_lru_eviction_and_persistence(tmp_path):
    LazyCache, *_ = _load_package()
    calls = []

    def compute(idx):
        calls.append(idx)
        return {'latents': torch.tensor([float(idx)])}

    cache = LazyCache(tmp_path, max_size_gb=0, max_items=3, compute_fn=compute, namespace='latents')
    assert cache.get_or_compute(0)['latents'].item() == 0
    assert cache.get_or_compute(1)['latents'].item() == 1
    assert cache.get_or_compute(2)['latents'].item() == 2
    assert cache.stats.misses == 3 and cache.stats.hits == 0
    # Touch 0 so 1 is the LRU victim
    assert cache.get_or_compute(0)['latents'].item() == 0
    assert cache.stats.hits == 1
    assert cache.get_or_compute(3)['latents'].item() == 3
    assert cache.stats.evictions >= 1
    assert 1 not in cache
    assert 0 in cache and 2 in cache and 3 in cache
    assert cache.stats.items <= 3
    # Reopen from disk: persisted entries remain readable without recompute.
    cache.close()
    reopened = LazyCache(tmp_path, max_size_gb=0, max_items=3, compute_fn=compute, namespace='latents')
    assert reopened.get_or_compute(3)['latents'].item() == 3
    assert reopened.stats.hits == 1
    reopened.clear()
    assert reopened.stats.items == 0
    reopened.close()


def test_local_source_and_plugin_registration(tmp_path):
    LazyCache, Sample, SampleSource, register_source, get_source, *_ = _load_package()
    for i in range(2):
        Image.new('RGB', (64, 32), (i * 100, 0, 0)).save(tmp_path / f'{i:03d}.png')
        (tmp_path / f'{i:03d}.txt').write_text(f'caption {i}', encoding='utf-8')
    src = get_source({'plugin': 'local', 'path': str(tmp_path)})
    assert len(src) == 2
    assert src.get(1).caption == 'caption 1'
    assert src.open_media(src.get(0).ref).size == (64, 32)

    class DummySource(SampleSource):
        name = 'dummy_test'

        def __len__(self):
            return 1

        def __iter__(self):
            yield Sample(ref='dummy://0', caption='hi', width=64, height=32)

        def get(self, index):
            return Sample(ref='dummy://0', caption='hi', width=64, height=32)

        def open_media(self, ref):
            return Image.new('RGB', (64, 32))

    register_source('dummy_test', lambda cfg: DummySource())
    assert isinstance(get_source({'plugin': 'dummy_test'}), DummySource)


def test_lazy_dataset_bucketing_and_compute(tmp_path):
    LazyCache, Sample, SampleSource, register_source, get_source, LazyLRUDataset, _sample_size = _load_package()
    (tmp_path / 'unused').mkdir()

    class FakeSource(SampleSource):
        name = 'fake'

        def __init__(self):
            self.data = [Sample(ref=f'fake://{i}', caption=f'cap {i}', width=320, height=320)
                         for i in range(8)]

        def __len__(self):
            return len(self.data)

        def __iter__(self):
            return iter(self.data)

        def get(self, index):
            return self.data[index]

        def open_media(self, ref):
            return Image.new('RGB', (320, 320), (10, 20, 30))

    register_source('fake', lambda cfg: FakeSource())

    class FakeModel:
        name = 'fake_model'
        framerate = None
        pixels_round_to_multiple = 32

        def get_vae(self):
            return 'vae'

        def get_text_encoders(self):
            return ['te']

        def get_call_vae_fn(self, vae):
            return lambda tensor: {'latents': tensor}

        def get_call_text_encoder_fn(self, te):
            return lambda caption, is_video: {'text_embeds': torch.zeros(1, 4)}

        def model_specific_dataset_config_validation(self, cfg):
            pass

    # Fake DatasetManager._handle_task loop driven directly by our queue.
    class FakeQueue:
        def __init__(self, model):
            self.model = model
            self.tasks = []

        def put(self, task):
            self.tasks.append(task)
            self._handle(task)

        def _handle(self, task):
            if task[0] == 0:
                tensor = task[1]
                pipe = task[3]
                pipe.send({'latents': tensor})
            else:
                pipe = task[4]
                pipe.send({'text_embeds': torch.zeros(1, 4)})

    cfg = {
        'source': {'plugin': 'fake'},
        'lazy_cache': {'max_size_gb': 0, 'max_items': 4, 'cache_dir': str(tmp_path / 'cache')},
        'directory': [{'path': str(tmp_path / 'unused'), 'num_repeats': 1}],
        'resolutions': [320],
        'enable_ar_bucket': False,
    }
    ds = LazyLRUDataset(cfg, FakeModel(), skip_dataset_validation=True)
    ds.manager = types.SimpleNamespace(_handle_task=lambda task: None)
    q = FakeQueue(FakeModel())
    ds.bind_queue(q)
    ds.post_init(0, 1, {None: 1}, 1, {None: 1})
    assert len(ds.size_bucket_datasets) == 1
    assert len(ds.latent_cache) == 0  # nothing pre-cached
    item = ds[0]
    assert 'latents' in item and 'text_embeds' in item and 'caption' in item
    assert ds.latent_cache.stats.misses >= 1
    # Second read of the same sample should hit the LRU cache (no new GPU task).
    before = len(q.tasks)
    ds[0]
    assert len(q.tasks) == before
