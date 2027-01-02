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

    # Minimal stand-in for upstream DatasetManager._handle_task: synchronous
    # execution in the training process, with the upstream task payload shape.
    class FakeManager:
        def __init__(self, model):
            self.model = model
            self.tasks = []
            self.shapes = []

        def _handle_task(self, task):
            self.tasks.append(task)
            if task[0] == 0:
                tensor, control_tensor, audio_list, pipe = task[1:]
                # upstream stacks (C,H,W) samples into (B,C,H,W); video-capable
                # pipelines produce (B,C,F,H,W) for a single image frame.
                assert tensor.ndim in (4, 5), tensor.shape
                assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
                self.shapes.append(tuple(tensor.shape))
                pipe.send({'latents': torch.zeros(1, 2, 16, 16)})
            else:
                caption, is_video, control_file, pipe = task[1:]
                pipe.send({'text_embeds': torch.zeros(1, 4)})

    cfg = {
        'source': {'plugin': 'fake'},
        'lazy_cache': {'max_size_gb': 0, 'max_items': 4, 'cache_dir': str(tmp_path / 'cache')},
        'directory': [{'path': str(tmp_path / 'unused'), 'num_repeats': 1}],
        'resolutions': [320],
        'enable_ar_bucket': False,
    }
    fm = FakeModel()
    mgr = FakeManager(fm)
    ds = LazyLRUDataset(cfg, fm, skip_dataset_validation=True)
    ds.manager = mgr
    ds.bind_queue(None)
    ds.post_init(0, 1, {None: 1}, 1, {None: 1})
    assert len(ds.size_bucket_datasets) == 1
    assert len(ds.latent_cache) == 0  # nothing pre-cached
    item = ds[0]
    assert 'latents' in item and 'text_embeds' in item and 'caption' in item
    assert ds.latent_cache.stats.misses >= 1
    # Second read of the same sample should hit the LRU cache (no new GPU task).
    before = len(mgr.tasks)
    ds[0]
    assert len(mgr.tasks) == before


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

    src = bl.BooruLiveSource({'sources': ['danbooru2026'], 'max_samples': 2, 'allow_tar_scan': True})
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
    (gs / 'model.safetensors').write_bytes(b'weights')
    calls = {}
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(res, 'read_latest_json', lambda repo, token='', repo_type=None: {
        'path_in_repo': 'run1/global_step10'})
    def fake_snapshot(repo, local_dir, allow_patterns=None, token='', repo_type=None):
        calls.update(repo=repo, local_dir=str(local_dir), allow_patterns=allow_patterns,
                     repo_type=repo_type)
    monkeypatch.setattr(res, '_snapshot_download', fake_snapshot)
    assert res.download_checkpoint('hzr12/test', 'run1/global_step10', out) == 'run1'
    # DeepSpeed's engine.load_checkpoint(run_dir) expects <run>/latest and
    # <run>/<tag>/... — the checkpoint dir name must stay intact.
    assert (out / 'run1' / 'latest').read_text() == 'global_step10'
    assert (out / 'run1' / 'global_step10' / 'model.safetensors').exists()
    # The snapshot must be rooted at output_dir so repo-relative paths land at
    # output_dir/run1/global_step10 (not output_dir/run1/run1/global_step10).
    assert calls['local_dir'] == str(out)
    assert 'run1/global_step10/**/*' in calls['allow_patterns']
    # repo_type is forwarded (needed for dataset-type repos).
    out2 = tmp_path / 'output2'
    (out2 / 'run2' / 'global_step7').mkdir(parents=True)
    (out2 / 'run2' / 'global_step7' / 'model.safetensors').write_bytes(b'w')
    assert res.download_checkpoint('hzr12/test', 'run2/global_step7', out2,
                                   repo_type='dataset') == 'run2'
    assert calls['repo_type'] == 'dataset'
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


def test_lazy_cache_shared_budget_across_namespaces(tmp_path):
    LazyCache, *_ = _load_package()
    a = LazyCache(tmp_path, max_size_gb=0, max_items=2, namespace='latents')
    b = LazyCache(tmp_path, max_size_gb=0, max_items=2, namespace='te_1')
    a.get_or_compute(0, compute_fn=lambda i: {'v': torch.tensor([0.0])})
    b.get_or_compute(0, compute_fn=lambda i: {'v': torch.tensor([1.0])})
    assert len(a) == len(b) == 2
    # Touch a's entry 0 so b's entry 0 becomes the global LRU victim.
    a.get_or_compute(0)
    # Budget is shared across namespaces: the 2 entries already fill it.
    a.get_or_compute(1, compute_fn=lambda i: {'v': torch.tensor([2.0])})
    total = len(a)  # len() = all entries in the shared database
    assert total == 2
    assert a.stats.items == total
    # LRU victim is namespace b's entry 0 (least recently touched globally).
    assert 0 not in b
    assert 0 in a and 1 in a
    # clear() must only remove the caller's namespace.
    a.clear()
    assert len(a) == 0 and len(b) == 0  # b's entry was evicted above; add one back
    b.get_or_compute(5, compute_fn=lambda i: {'v': torch.tensor([1.0])})
    assert len(b) == 1 and 5 in b
    a.close(); b.close()


def test_lazy_cache_rejects_unbounded_config(tmp_path):
    LazyCache, *_ = _load_package()
    with pytest.raises(ValueError):
        LazyCache(tmp_path, max_size_gb=0, max_items=None)
    c = LazyCache(tmp_path, max_size_gb=-1, max_items=5)
    assert c.max_bytes is None and c.max_items == 5
    c.close()


def test_lazy_cache_windows_safe_filenames(tmp_path):
    LazyCache, *_ = _load_package()
    c = LazyCache(tmp_path, max_size_gb=0, max_items=5,
                  namespace='abc:latents')
    c.get_or_compute(3, compute_fn=lambda i: {'v': torch.tensor([1.0])})
    files = list(tmp_path.glob('*.pt'))
    assert len(files) == 1 and ':' not in files[0].name
    c.close()


def test_lazy_dataset_pipeline_input_normalised_once(tmp_path):
    """The VAE input must be [0,1] (upstream scales to [-1,1] itself),
    RGB, (B,C,H,W) or (B,C,F,H,W), with center-crop not stretch."""
    _load_package()
    from lazy_cache.dataset import _LazySampleAccess
    from lazy_cache.source import Sample, SampleSource
    from PIL import Image

    class Src(SampleSource):
        def __init__(self):
            self.img = Image.new('RGB', (64, 32), (255, 255, 255))

        def __len__(self):
            return 1

        def get(self, i):
            return Sample(ref='x', caption='', width=64, height=32)

        def open_media(self, ref):
            return self.img

    src = Src()
    acc = _LazySampleAccess(src, support_video=False, round_height=16, round_width=16)
    t = acc((None, 'x'), None, (1.0, 64, 64, 1))[0][0]
    assert t.shape == (3, 64, 64)
    assert float(t.min()) >= 0.0 and float(t.max()) <= 1.0
    acc_video = _LazySampleAccess(src, support_video=True, round_height=16, round_width=16)
    tv = acc_video((None, 'x'), None, (1.0, 64, 64, 1))[0][0]
    assert tv.shape == (3, 1, 64, 64)  # single image = 1 frame for video models


def test_lazy_dataset_cache_keys_do_not_collide_across_buckets(tmp_path):
    LazyCache, Sample, SampleSource, register_source, get_source, LazyLRUDataset, _sample_size = _load_package()
    import lazy_cache.dataset as lcd

    # Two samples, one portrait and one landscape -> two size buckets.
    class Src(SampleSource):
        data = [Sample(ref='p', caption='portrait', width=320, height=640),
                Sample(ref='l', caption='landscape', width=640, height=320)]

        def __len__(self):
            return 2

        def __iter__(self):
            return iter(self.data)

        def get(self, i):
            return self.data[i]

        def open_media(self, ref):
            return Image.new('RGB', (640 if ref == 'l' else 320, 320 if ref == 'l' else 640))

    register_source('two_buckets', lambda cfg: Src())

    class FakeModel:
        name = 'fake_two'
        framerate = None
        pixels_round_to_multiple = 32

        def get_vae(self):
            return 'vae'

        def get_text_encoders(self):
            return []

        def get_call_vae_fn(self, vae):
            return lambda tensor: {'latents': tensor}

    latent_records = []

    class Mgr:
        def _handle_task(self, task):
            tensor, control, audio, pipe = task[1:]
            latent_records.append(tuple(tensor.shape))
            pipe.send({'latents': tensor})

    cfg = {
        'source': {'plugin': 'two_buckets'},
        'lazy_cache': {'max_size_gb': 0, 'max_items': 10, 'cache_dir': str(tmp_path / 'cache')},
        'directory': [{'path': str(tmp_path), 'num_repeats': 1}],
        'resolutions': [320],
        'enable_ar_bucket': True,
        'min_ar': 0.5,
        'max_ar': 2.0,
        'num_ar_buckets': 3,
    }
    ds = LazyLRUDataset(cfg, FakeModel(), skip_dataset_validation=True)
    ds.manager = Mgr()
    ds.bind_queue(None)
    # Both buckets must exist and compute their own latents (no key collision).
    assert len(ds.size_bucket_datasets) == 2
    for i in range(len(ds.size_bucket_datasets)):
        ds.size_bucket_datasets[i][0]
    assert len(latent_records) == 2
    shapes = sorted(latent_records)
    assert len(set(shapes)) == 2  # different bucket geometries -> distinct latents


def test_upload_interval_cli_override_and_upload_file_kwargs(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.uploader as up

    cfg = {'auto_upload': {'repo_id': 'a/b', 'upload_interval_minutes': 20}}
    args = types.SimpleNamespace(upload_interval=7.5, upload_repo=None)
    c = up.UploadConfig.from_config(cfg, args)
    assert c.upload_interval_minutes == 7.5
    c2 = up.UploadConfig.from_config(cfg, types.SimpleNamespace(upload_interval=None, upload_repo=None))
    assert c2.upload_interval_minutes == 20.0

    calls = []

    class FakeApi:
        def login(self, token): pass
        def create_model(self, *a, **k): pass
        def upload_file(self, **kw):
            assert 'max_workers' not in kw and 'endpoint' not in kw, kw
            calls.append(('file', kw))
        def upload_folder(self, **kw):
            calls.append(('folder', kw))

    class F(up.ModelScopeUploader):
        def _sdk(self):
            return lambda: FakeApi()

    u = F(up.UploadConfig(repo_id='a/b', token='t'))
    f = tmp_path / 'latest.json'; f.write_text('{}')
    d = tmp_path / 'run'; d.mkdir(); (d / 'x').write_text('y')
    u.upload(up.UploadTask(local_path=f, path_in_repo='latest.json', kind='pointer'))
    u.upload(up.UploadTask(local_path=d, path_in_repo='run', kind='model'))
    assert calls[0][0] == 'file' and calls[1][0] == 'folder'
    assert 'max_workers' in calls[1][1]


def test_upload_shutdown_is_bounded(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import time as _time
    import auto_upload.uploader as up

    class SlowUploader:
        def upload(self, task):
            _time.sleep(5)

    cfg = up.UploadConfig(repo_id='a/b', upload_interval_minutes=0, include_latest_json=False)
    task = up.UploadTask(local_path=tmp_path / 'x', path_in_repo='r/x', kind='model', sha256='s')
    mgr = up.UploadManager(cfg, SlowUploader(), lambda: None)
    mgr.enqueue(task)
    t0 = _time.monotonic()
    mgr.shutdown(timeout=0.3)
    assert _time.monotonic() - t0 < 3.0  # must not block on the 5s upload


def test_fingerprint_walks_nested_files(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.uploader as up
    d = tmp_path / 'global_step5'
    (d / 'sub').mkdir(parents=True)
    (d / 'a.txt').write_text('a')
    (d / 'sub' / 'b.bin').write_text('b')
    fp1 = up._fingerprint(d)
    (d / 'sub' / 'b.bin').write_text('changed-nested-content')
    fp2 = up._fingerprint(d)
    assert fp1 != fp2


def test_booru_live_nl_ratio_order_independent():
    _install_stubs()
    import lazy_cache.booru_live as bl
    # prefix counts are a deterministic function of index only
    flags = [bl.BooruLiveSource._nl_flags(i, 0.35, 0.15) for i in range(1000)]
    assert sum(1 for f, _ in flags if f) == 350
    assert sum(1 for f, e in flags if f and e) == 52  # floor(350*0.15)
    assert bl.BooruLiveSource._nl_flags(3, 0.35, 0.15) == flags[3]


def test_run_sh_max_steps_is_top_level(tmp_path):
    import re, tomllib
    text = (Path(__file__).resolve().parents[1] / 'run.sh').read_text(encoding='utf-8')
    # max_steps must be emitted before any TOML table header in the main config.
    m = re.search(r'cat > "\$CONFIG_MAIN" <<EOF\n(.*?)\nEOF', text, re.S)
    assert m, 'main TOML heredoc not found'
    tpl = m.group(1)
    assert '$MAX_STEPS_LINE' in tpl
    assert tpl.index('$MAX_STEPS_LINE') < tpl.index('[model]')
    # Render the heredoc with dummy values and parse it as real TOML: max_steps
    # must land at the root, not inside [auto_upload].
    rendered = tpl.replace('$MAX_STEPS_LINE', 'max_steps = 50')
    rendered = re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}?", '1', rendered)
    rendered = rendered.replace("= '1'", "= 'x'")
    data = tomllib.loads(rendered)
    assert data.get('max_steps') == 50
    assert 'max_steps' not in data.get('auto_upload', {})


def test_config_copy_redacts_secrets(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # utils.common imports deepspeed at module load; stub like _install_stubs does
    _install_stubs()
    from utils.common import copy_config_redacted
    src = tmp_path / 'train.toml'
    src.write_text("[auto_upload]\nrepo_id = 'a/b'\ntoken = 'ms-secret'\napi_key = 'sk-1'\nprivate = true\n[model]\ntype = 'anima'\n[[extra]]\nsecret = 'nested-secret'\n", encoding='utf-8')
    dst = tmp_path / 'out.toml'
    copy_config_redacted(src, dst)
    text = dst.read_text(encoding='utf-8')
    assert 'ms-secret' not in text and 'sk-1' not in text and 'nested-secret' not in text
    assert 'a/b' in text and 'anima' in text and 'private = true' in text
    # original untouched
    assert 'ms-secret' in src.read_text(encoding='utf-8')


def test_gelbooru_offset_formula_matches_tar_layout(tmp_path):
    """Offsets derived from (id, file_size) + ascending-id order must match tarfile."""
    import numpy as np
    _install_stubs()
    import lazy_cache.booru_live as bl
    ids = [1001, 2001, 5001, 9001, 12001]
    payloads = [bytes([i]) * (300 * i + 17) for i in range(len(ids))]
    tar_path = tmp_path / '0001.tar'
    with tarfile.open(tar_path, 'w') as tf:
        d = tarfile.TarInfo('0001'); d.type = tarfile.DIRTYPE; d.size = 0
        tf.addfile(d)
        for iid, data in zip(ids, payloads):
            info = tarfile.TarInfo(f'0001/{iid}.webp')
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    want = {}
    with tarfile.open(tar_path, 'r:') as tf:
        for m in tf:
            if m.isfile():
                want[int(m.name.rsplit('/', 1)[-1].split('.')[0])] = (m.offset_data, m.size)
    # Same math as _GelbooruTarOffsets._load
    ssz = np.array([len(x) for x in payloads], dtype=np.int64)
    pad = ((ssz + 511) // 512) * 512
    head_pos = 512 + np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(512 + pad[:-1], dtype=np.int64)))
    off = head_pos + 512
    for k, iid in enumerate(ids):
        assert (int(off[k]), int(ssz[k])) == want[iid]


def test_booru_get_skips_ids_missing_from_image_index():
    _install_stubs()
    import lazy_cache.booru_live as bl

    idx = bl._Index(['danbooru2026'], {'sfw': 100, 'nsfw': 0})
    for iid in range(1000, 1080):
        idx._entries[iid] = ('danbooru2026', 'sfw', 'g', 0)
        idx._by_bucket['sfw'].append(iid)
    idx._counts['sfw'] = 80
    idx._rg_cache[('danbooru2026', 0)] = {iid: 'blue_eyes 1girl' for iid in range(1000, 1080)}
    idx._ready.set()

    monkeypatch = pytest.MonkeyPatch()
    # Offline: neither the metadata scan thread nor index warm-up should start.
    monkeypatch.setattr(bl._Index, 'start', lambda self: None)
    monkeypatch.setattr(bl.BooruLiveSource, '_start_background', lambda self: None)

    src = bl.BooruLiveSource({'sources': ['danbooru2026'], 'max_samples': 20, 'nl_ratio': 0.0,
                              'include_essence': False})
    src._index = idx
    # Half the ids have no image-index entry (like ~7% of danbooru metadata).
    monkeypatch.setattr(bl.BooruLiveSource, '_is_indexed',
                        lambda self, source, iid: iid % 2 == 0)
    for i in range(10):
        s = src.get(i)
        assert s.meta['id'] % 2 == 0, 'sampled an id without image-index entry'
        assert s.caption, 'sampled without caption'
    monkeypatch.undo()


def test_upload_keeps_two_newest_local_checkpoints(tmp_path):
    """After a checkpoint upload finishes, only the newest 2 global_step dirs
    stay on disk; queued ones and non-checkpoint dirs are never deleted."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.uploader as up

    run = tmp_path / 'output' / 'run1'
    (run / 'epoch1').mkdir(parents=True)
    (run / 'latest').write_text('global_step40')
    for step in (10, 20, 30, 40):
        d = run / f'global_step{step}'
        d.mkdir()
        (d / 'state.bin').write_bytes(b'x' * 10)

    uploaded = []
    gate = __import__('threading').Event()
    started = __import__('threading').Event()

    class FakeUploader:
        def upload(self, task):
            if task.kind == 'checkpoint' and task.step == 40:
                started.set()
                gate.wait(5)  # hold the newest upload while older ones finish
            uploaded.append((task.kind, task.path_in_repo))

    cfg = up.UploadConfig(repo_id='hzr12/test', upload_interval_minutes=0,
                          include_latest_json=False, keep_local_checkpoints=2)
    mgr = up.UploadManager(cfg, FakeUploader(), lambda: None)
    for step in (10, 20, 30, 40):
        d = run / f'global_step{step}'
        mgr.enqueue(up.UploadTask(local_path=d, path_in_repo=f'run1/global_step{step}',
                                  kind='checkpoint', step=step, sha256=f's{step}'))
    assert started.wait(5)
    gate.set()
    mgr.enqueue(up.UploadTask(local_path=run / 'global_step10', path_in_repo='run1/x',
                              kind='checkpoint', step=10, sha256='dup'), wait=True)
    import time as _t
    deadline = _t.monotonic() + 5
    while _t.monotonic() < deadline and (run / 'global_step30').exists():
        _t.sleep(0.05)
    remaining = sorted(p.name for p in run.glob('global_step*'))
    assert remaining == ['global_step30', 'global_step40'], remaining
    assert (run / 'epoch1').is_dir() and (run / 'latest').is_file()
    mgr.shutdown()


def test_booru_caption_retries_transient_failures(monkeypatch):
    """A transient caption fetch failure must not make get() give up: the
    fetch is retried and later candidates still resolve."""
    _install_stubs()
    import lazy_cache.booru_live as bl

    idx = bl._Index(['danbooru2026'], {'sfw': 100, 'nsfw': 0})
    for iid in range(2000, 2060):
        idx._entries[iid] = ('danbooru2026', 'sfw', 'g', 0)
        idx._by_bucket['sfw'].append(iid)
    idx._counts['sfw'] = 60
    idx._ready.set()
    monkeypatch.setattr(bl._Index, 'start', lambda self: None)
    monkeypatch.setattr(bl.BooruLiveSource, '_start_background', lambda self: None)
    src = bl.BooruLiveSource({'sources': ['danbooru2026'], 'max_samples': 20,
                              'nl_ratio': 0.0, 'include_essence': False})
    src._index = idx
    monkeypatch.setattr(bl.BooruLiveSource, '_is_indexed', lambda self, source, iid: True)
    calls = {'n': 0}

    def flaky_captions(self, src_name, rg):
        calls['n'] += 1
        if calls['n'] == 1:
            self._note_error('caption danbooru2026 rg0: IOError: timeout')
            return None
        return {iid: 'blue_eyes 1girl' for iid in range(2000, 2060)}

    monkeypatch.setattr(bl._Index, '_fetch_captions', flaky_captions)
    monkeypatch.setattr(bl.time, 'sleep', lambda s: None)
    s = src.get(0)
    assert s.caption and 'blue eyes' in s.caption
    assert calls['n'] >= 2


def test_booru_get_error_includes_index_errors(monkeypatch):
    _install_stubs()
    import lazy_cache.booru_live as bl
    idx = bl._Index(['danbooru2026'], {'sfw': 100, 'nsfw': 0})
    for iid in range(3000, 3040):
        idx._entries[iid] = ('danbooru2026', 'sfw', 'g', 0)
        idx._by_bucket['sfw'].append(iid)
    idx._counts['sfw'] = 40
    idx._ready.set()
    monkeypatch.setattr(bl._Index, 'start', lambda self: None)
    monkeypatch.setattr(bl.BooruLiveSource, '_start_background', lambda self: None)
    monkeypatch.setattr(bl.time, 'sleep', lambda s: None)
    src = bl.BooruLiveSource({'sources': ['danbooru2026'], 'max_samples': 20,
                              'nl_ratio': 0.0, 'include_essence': False})
    src._index = idx
    monkeypatch.setattr(bl.BooruLiveSource, '_is_indexed', lambda self, source, iid: True)
    monkeypatch.setattr(bl._Index, 'caption', lambda self, iid, prefix='': None)
    idx._note_error('caption danbooru2026 rg0: IOError: boom')
    with pytest.raises(RuntimeError, match='boom'):
        src.get(0)


def test_lazy_dataset_async_prefetch_hides_io(tmp_path):
    """With prefetch enabled, I/O for later samples overlaps the first
    sample's processing; data is still correct and compute stays on the
    calling (training) thread."""
    import threading as _th
    import time as _time
    _load_package()
    import lazy_cache.dataset as lcd
    from lazy_cache.cache import LazyCache
    from lazy_cache.source import Sample, SampleSource
    from PIL import Image

    class SlowSrc(SampleSource):
        def __init__(self):
            self.data = [Sample(ref=f'ref://{i}', caption=f'cap {i}', width=320, height=320)
                         for i in range(12)]
            self.open_calls = []
            self.open_threads = set()

        def __len__(self):
            return len(self.data)

        def get(self, i):
            return self.data[i]

        def open_media(self, ref):
            self.open_threads.add(_th.current_thread().name)
            self.open_calls.append(ref)
            _time.sleep(0.4)
            return Image.new('RGB', (320, 320), (i := int(ref.split('//')[1]) * 10, 20, 30))

    class Mgr:
        def __init__(self):
            self.threads = set()

        def _handle_task(self, task):
            self.threads.add(_th.current_thread().name)
            if task[0] == 0:
                task[-1].send({'latents': torch.zeros(1, 2, 8, 8)})
            else:
                task[-1].send({'text_embeds': torch.zeros(1, 4)})

    src = SlowSrc()
    cache_dir = tmp_path / 'cache'
    mgr = Mgr()
    class Model:
        name = 'pf_model'
        pixels_round_to_multiple = 32
        framerate = None
        def get_vae(self): return 'v'
        def get_text_encoders(self): return ['te']
        def get_call_vae_fn(self, v): return lambda tensor: {'latents': tensor}
        def get_call_text_encoder_fn(self, te): return lambda caption, is_video: {'text_embeds': torch.zeros(1, 4)}

    acc = lcd._LazySampleAccess(src)
    sbd = lcd.LazySizeBucketDataset(
        list(range(12)), {}, (1.0, 320, 320, 1), src, {'path': str(tmp_path), 'num_repeats': 1},
        mgr, 1, False, access=acc,
        latent_cache=LazyCache(cache_dir, max_size_gb=0, max_items=100, namespace='l'),
        text_embedding_caches=[LazyCache(cache_dir, max_size_gb=0, max_items=100, namespace='t')],
        prefetch_semaphore=_th.Semaphore(3),
    )
    sbd.prefetch_samples = 6
    sbd.prefetch_workers = 3
    sbd.prefetch_start()
    try:
        # Let the workers download a few samples in the background.
        _time.sleep(0.9)
        n_before = len(src.open_calls)
        t0 = _time.monotonic()
        items = [sbd[i] for i in range(6)]
        elapsed = _time.monotonic() - t0
        assert all('latents' in it and 'text_embeds' in it for it in items)
        # GPU-style work must have run on the training thread only.
        assert mgr.threads == {_th.current_thread().name}, mgr.threads
        # Prefetch workers did the downloads on their own threads.
        assert any(t.startswith('lazy-prefetch') for t in src.open_threads), src.open_threads
        # Much faster than 6 * 0.4s serial download.
        assert elapsed < 1.8, elapsed
        assert n_before >= 1
    finally:
        sbd.prefetch_stop()


def test_run_sh_generates_prefetch_and_local_retention(tmp_path):
    """run.sh's generated main/data TOMLs enable async prefetch and keep 2
    local checkpoints, and auto-resume is the default entry point."""
    import re, tomllib
    text = (Path(__file__).resolve().parents[1] / 'run.sh').read_text(encoding='utf-8')
    assert 'AUTO_RESUME="${AUTO_RESUME:-1}"' in text
    assert '--fresh)' in text
    m = re.search(r'cat > "\$CONFIG_DATA" <<EOF\n(.*?)\nEOF', text, re.S)
    assert m, 'data TOML heredoc not found'
    tpl = m.group(1)
    assert 'prefetch_samples = $PREFETCH_SAMPLES' in tpl
    assert 'prefetch_workers = $PREFETCH_WORKERS' in tpl
    rendered = tpl.replace('$BOORU_SFW', '3000').replace('$BOORU_NSFW', '2500')
    rendered = rendered.replace('$SOURCES_TOML', "['danbooru2026']")
    rendered = re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}?", '1', rendered)
    rendered = rendered.replace("= '1'", "= 'x'")
    data = tomllib.loads(rendered)
    assert 'prefetch_samples' in data['lazy_cache'] and 'prefetch_workers' in data['lazy_cache']
    m = re.search(r'cat > "\$CONFIG_MAIN" <<EOF\n(.*?)\nEOF', text, re.S)
    tpl = m.group(1)
    assert 'keep_local_checkpoints = $KEEP_LOCAL_CHECKPOINTS' in tpl
    rendered = tpl.replace('$MAX_STEPS_LINE', '')
    rendered = re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}?", '1', rendered)
    rendered = rendered.replace("= '1'", "= 'x'")
    main = tomllib.loads(rendered)
    assert main['auto_upload']['keep_local_checkpoints'] == 1


def test_resume_reuses_newer_local_checkpoint(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.resume as res
    out = tmp_path / 'output'
    run = out / 'run1'
    for step in (10, 20):
        (run / f'global_step{step}').mkdir(parents=True)
    (run / 'latest').write_text('global_step10')
    (run / '.ms_resume_complete').write_text('done')
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(res, 'read_latest_json', lambda *a, **k: {'path_in_repo': 'run1/global_step10'})
    assert res.auto_resume('a/b', out) == 'run1'
    # Remote latest points to step 10 but local already has step 20 -> use 20.
    assert (run / 'latest').read_text() == 'global_step20'
    monkeypatch.undo()


def test_auto_resume_failure_starts_fresh(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import auto_upload.resume as res
    monkeypatch = pytest.MonkeyPatch()
    calls = {'n': 0}

    def boom(*a, **k):
        calls['n'] += 1
        raise IOError('network down')
    monkeypatch.setattr(res, 'read_latest_json', boom)
    monkeypatch.setattr(res.time if hasattr(res, 'time') else __import__('time'), 'sleep', lambda s: None)
    assert res.auto_resume('a/b', tmp_path) is None
    assert calls['n'] == 3
    monkeypatch.undo()


def test_shutdown_flushes_async_enqueue_and_failed_checkpoint_is_kept(tmp_path):
    """A checkpoint whose fingerprint+enqueue is still in flight is included in
    the exit drain; a checkpoint whose upload failed is never deleted."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __import__('test.test_lazy_cache', fromlist=['_install_stubs'])._install_stubs()
    import auto_upload.uploader as up
    import importlib
    import sys as _sys
    _sys.modules.pop('utils.saver', None)  # earlier tests may have installed a stub
    sv = importlib.import_module('utils.saver')

    run = tmp_path / 'output' / 'run1'
    for step in (10, 20, 30):
        d = run / f'global_step{step}'
        d.mkdir(parents=True)
        (d / 'state.bin').write_bytes(b'x' * (step * 100))
    uploaded = []

    class FlakyUploader:
        def upload(self, task):
            if task.kind == 'checkpoint' and task.step == 20:
                raise IOError('network down')
            uploaded.append((task.kind, task.path_in_repo, task.step))

    cfg = up.UploadConfig(repo_id='a/b', upload_interval_minutes=0, include_latest_json=False,
                          keep_local_checkpoints=2)
    mgr = up.UploadManager(cfg, FlakyUploader(), lambda: None)
    for step in (10, 20, 30):
        sv._enqueue_artifact_async(mgr, run / f'global_step{step}', f'run1/global_step{step}',
                                   'checkpoint', step)
    # Shutdown must wait for the async fingerprint/enqueue threads first.
    mgr.shutdown(timeout=15)
    assert any(k == 'checkpoint' and s == 30 for k, _, s in uploaded), uploaded
    # Failed checkpoint (20) must still be on disk, as must the newest (30);
    # the already-uploaded old one (10) is deleted to satisfy keep=2.
    names = sorted(p.name for p in run.glob('global_step*'))
    assert 'global_step20' in names and 'global_step30' in names, names
    assert 'global_step10' not in names, names
