"""CPU-only offline tests for the Form-B lazy LRU cache extension.

Uses stub modules for heavy CUDA dependencies (deepspeed, ComfyUI, etc.) so
the tests run anywhere with PyTorch + Pillow + numpy, without a GPU or models.
"""

import importlib.util
import io
import tarfile
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _install_stubs():
    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    """Install minimal stubs for upstream modules imported by utils.dataset."""
    names = [
        'utils',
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
                 'safetensors', 'comfy.utils', 'utils']:
        sys.modules[name].__path__ = []
    sys.modules['utils'].__path__ = [str(Path(__file__).resolve().parents[1] / 'utils')]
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
    _install_stubs()
    sys.path.insert(0, str(repo))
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


def test_auto_upload_manager_periodic_exit_and_dedup(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from auto_upload.uploader import UploadConfig, UploadManager, UploadTask

    uploaded = []

    class FakeUploader:
        def upload(self, task):
            uploaded.append((task.path_in_repo, task.sha256))

    cfg = UploadConfig(repo_id='hzr12/test', upload_interval_minutes=0)
    cfg.include_latest_json = False
    tasks = [UploadTask(local_path=tmp_path / 'global_step10', path_in_repo='run/global_step10',
                        kind='checkpoint', step=10, sha256='abc')]
    mgr = UploadManager(cfg, FakeUploader(), lambda: tasks[0])
    mgr.enqueue(tasks[0], wait=True)
    assert uploaded == [('run/global_step10', 'abc')]
    # Duplicate enqueue with same sha256 must be ignored.
    mgr.enqueue(tasks[0], wait=True)
    assert len(uploaded) == 1
    # Exit drain must upload nothing new if nothing changed.
    mgr.shutdown()
    assert len(uploaded) == 1


def test_booru_live_source_with_mocked_range(tmp_path):
    _install_stubs()
    import lazy_cache.booru_live as bl
    from lazy_cache.source import get_source

    class FakeHTTPRange(io.RawIOBase):
        def __init__(self, url):
            self.url = url
            self.pos = 0
            self.data = b''
        def readable(self):
            return True
        def seekable(self):
            return True
        def seek(self, off, whence=0):
            self.pos = off
            return self.pos
        def read(self, n=-1):
            return b''

    # Index parquet + caption fetches are stubbed; no network needed.
    idx = bl._Index(['danbooru2026'], {'sfw': 10, 'nsfw': 0})
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(bl, '_HTTPRange', FakeHTTPRange)
    idx._entries[1001] = ('danbooru2026', 'sfw', 'g', 0)
    idx._by_bucket['sfw'].append(1001)
    idx._counts['sfw'] = 1
    idx._rg_cache[( 'danbooru2026', 0)] = {1001: 'blue_eyes 1girl'}
    idx._ready.set()

    src = bl.BooruLiveSource({'sources': ['danbooru2026'], 'max_samples': 2})
    monkeypatch.setattr(src, '_index', idx)
    sample = src.get(0)
    assert sample.ref == 'booru://danbooru2026/0001/1001.webp'
    assert 'blue eyes' in sample.caption.lower()
    assert sample.meta['id'] == 1001
    # open_media with a local tar file builds a valid PIL image.
    tar_path = tmp_path / '0001.tar'
    img_bytes = io.BytesIO()
    Image.new('RGB', (64, 32), (200, 100, 50)).save(img_bytes, format='PNG')
    with tarfile.open(tar_path, 'w') as tf:
        info = tarfile.TarInfo('0001/1001.webp')
        info.size = len(img_bytes.getvalue())
        tf.addfile(info, io.BytesIO(img_bytes.getvalue()))
    def _local_stream(path):
        return open(path, 'rb')
    monkeypatch.setattr(bl, '_range_stream', lambda url: _local_stream(tar_path))
    assert src.open_media(sample.ref).size == (64, 32)
    monkeypatch.undo()


def test_booru_live_essence_nl_ratio(tmp_path):
    _install_stubs()
    import lazy_cache.booru_live as bl

    idx = bl._Index(['danbooru2026'], {'sfw': 100, 'nsfw': 0})
    idx._entries[1001] = ('danbooru2026', 'sfw', 'g', 0)
    idx._by_bucket['sfw'].append(1001)
    idx._counts['sfw'] = 1
    idx._rg_cache[('danbooru2026', 0)] = {1001: 'blue_eyes 1girl'}
    idx._ready.set()

    monkeypatch = pytest.MonkeyPatch()
    def _fake_essence_triple(self, shard, want_stem=None):
        yield 'abc', {'img': b'PNG', 'json': {'source': 'danbooru', 'rating': 'g'},
                     'txt': 'a natural language description'}
    monkeypatch.setattr(bl.BooruLiveSource, '_essence_triple', _fake_essence_triple)

    src = bl.BooruLiveSource({'sources': ['danbooru2026'], 'max_samples': 100,
                              'include_essence': True, 'nl_ratio': 0.35, 'nl_e621_ratio': 0.0})
    monkeypatch.setattr(src, '_index', idx)
    nl = sum(1 for i in range(100) if src.get(i).ref.startswith('booru://essence/'))
    assert nl == 35  # exact 35% strict per-sample ratio
    assert 'natural language' in next(src.get(i).caption for i in range(100)
                                       if src.get(i).ref.startswith('booru://essence/'))
    monkeypatch.undo()


def test_resume_from_modelscope_latest(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.resume as res

    out = tmp_path / 'output'
    gs = out / 'run1' / 'global_step10'
    gs.mkdir(parents=True)
    (gs / 'latest').write_text('global_step10')
    (gs / 'model.safetensors').write_bytes(b'weights')
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(res, 'read_latest_json', lambda repo, token='': {
        'path_in_repo': 'run1/global_step10'})
    monkeypatch.setattr(res, '_snapshot_download', lambda repo, local_dir,
                        allow_patterns=None, token='': None)
    assert res.download_checkpoint('hzr12/test', 'run1/global_step10', out) == 'run1'
    assert (out / 'run1' / 'latest').exists()
    assert (out / 'run1' / 'model.safetensors').exists()
    monkeypatch.undo()


def test_auto_upload_fingerprint_and_latest_checkpoint_only(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.uploader as up

    gs = tmp_path / 'output' / 'run1' / 'global_step10'
    gs.mkdir(parents=True)
    (gs / 'latest').write_text('global_step10')
    (gs / 'model.safetensors').write_bytes(b'x')
    fp1 = up._fingerprint(gs)
    assert fp1 and len(fp1) == 64
    (gs / 'model.safetensors').write_bytes(b'xyz')
    assert up._fingerprint(gs) != fp1  # content/mtime change -> distinct key

    uploaded_latest = []
    class FakeUploader:
        def upload(self, task):
            uploaded_latest.append(task.path_in_repo)
    cfg = up.UploadConfig(repo_id='hzr12/test', upload_interval_minutes=0)
    cfg.include_latest_json = True
    model_task = up.UploadTask(local_path=gs, path_in_repo='run1/epoch1', kind='model', sha256='a')
    ckpt_task = up.UploadTask(local_path=gs, path_in_repo='run1/global_step10',
                              kind='checkpoint', sha256='b')
    mgr = up.UploadManager(cfg, FakeUploader(), lambda: model_task,
                           on_latest_checkpoint=lambda: ckpt_task)
    mgr.enqueue(model_task, wait=True)
    assert uploaded_latest == ['run1/epoch1']  # model uploaded, latest.json NOT updated
    mgr.enqueue(ckpt_task, wait=True)
    assert uploaded_latest[-2:] == ['run1/global_step10', 'latest.json']
    # Duplicate enqueue of the same checkpoint is ignored.
    mgr.enqueue(ckpt_task, wait=True)
    assert len(uploaded_latest) == 3
    mgr.shutdown()
