"""Upload local training artifacts to ModelScope asynchronously.

Standalone: does NOT depend on any project other than diffusion-pipe itself.
The ModelScope SDK (`modelscope` / `modelscope_hub`) is optional and imported
lazily; if it is missing you can supply `--upload_command` pointing to any CLI
that accepts ``<repo_id> <local_path> <path_in_repo>`` (e.g. `ms upload`,
`modelscope upload`, or a custom script).

Triggers:
  * After every `Saver.save_checkpoint()` / `Saver.save_model()` (i.e. every
    `checkpoint_every_n_minutes`, `checkpoint_every_n_epochs`,
    `save_every_n_epochs`, `save_every_n_steps`, and the `save` / `save_quit`
    signal files).
  * Periodically every `upload_interval_minutes` even if no new checkpoint was
    written (uploads the latest completed artifact, deduplicated by path+mtime).
  * On process exit (normal completion, `sys.exit` from `save_quit`, SIGINT /
    SIGTERM): a final synchronous drain waits for in-flight uploads and enqueues
    the newest artifact if it has changed since the last upload.

The training loop is never blocked: uploads run in a single daemon worker thread
with a FIFO queue, and the latest-completed artifact wins if the queue backs up.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(path: Path) -> str:
    """Stable content fingerprint for a file or directory.

    Uses sha256 of `model.safetensors` when present (single big weight file),
    otherwise a fast size+mtime+name digest over the directory.  This gives a
    distinct key for DeepSpeed `global_stepN` checkpoints that have no
    `model.safetensors`, preventing duplicate uploads of the same checkpoint.
    """
    path = Path(path)
    h = hashlib.sha256()
    model = path / 'model.safetensors'
    if model.is_file():
        h.update(model.name.encode())
        h.update(str(model.stat().st_size).encode())
        h.update(_sha256_file(model).encode())
        return h.hexdigest()
    if path.is_file():
        h.update(path.name.encode())
        h.update(str(path.stat().st_size).encode())
        h.update(_sha256_file(path).encode())
        return h.hexdigest()
    if not path.is_dir():
        return ''
    for p in sorted(path.iterdir(), key=lambda x: x.name):
        if p.is_file():
            st = p.stat()
            h.update(f'{p.name}:{st.st_size}:{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()


@dataclass
class UploadTask:
    local_path: Path
    path_in_repo: str
    kind: str                 # 'checkpoint' | 'model'
    step: int = 0
    sha256: str = ''
    created_at: float = field(default_factory=time.time)


@dataclass
class UploadConfig:
    repo_id: str = ''
    token: str = ''
    upload_interval_minutes: float = 20.0
    max_workers: int = 4
    private: bool = True
    repo_type: str = 'model'
    endpoint: str = ''
    upload_command: str = ''
    include_latest_json: bool = True
    keep_local: bool = True

    @classmethod
    def from_config(cls, config: dict[str, Any], args: Any = None) -> 'UploadConfig | None':
        tbl = config.get('auto_upload', None)
        if tbl is None and not (args and getattr(args, 'upload_repo', None)):
            return None
        tbl = dict(tbl or {})
        repo = os.environ.get('MODELSCOPE_REPO', tbl.get('repo_id', ''))
        token = os.environ.get('MODELSCOPE_TOKEN', tbl.get('token', ''))
        if args and getattr(args, 'upload_repo', None):
            repo = args.upload_repo
        if not repo:
            raise ValueError('auto_upload requires repo_id (or MODELSCOPE_REPO / --upload_repo)')
        return cls(
            repo_id=repo,
            token=token,
            upload_interval_minutes=float(tbl.get('upload_interval_minutes', 20.0)),
            max_workers=int(tbl.get('max_workers', 4)),
            private=bool(tbl.get('private', True)),
            repo_type=str(tbl.get('repo_type', 'model')),
            endpoint=str(tbl.get('endpoint', '')),
            upload_command=str(tbl.get('upload_command', '')),
            include_latest_json=bool(tbl.get('include_latest_json', True)),
            keep_local=bool(tbl.get('keep_local', True)),
        )


class ModelScopeUploader:
    """Thin wrapper over ModelScope SDK CLI or a user-provided CLI command."""

    def __init__(self, cfg: UploadConfig):
        self.cfg = cfg
        self._login_done = False

    def _sdk(self):
        try:
            from modelscope.hub.api import HubApi  # type: ignore
            return HubApi
        except Exception as e:  # pragma: no cover - optional dependency
            raise RuntimeError(
                'ModelScope SDK not installed. Install `pip install modelscope`, '
                'or set [auto_upload] upload_command to a CLI that accepts '
                '<repo_id> <local_path> <path_in_repo>.'
            ) from e

    def ensure_repo(self) -> None:
        if self._login_done:
            return
        if self.cfg.upload_command:
            self._login_done = True
            return
        HubApi = self._sdk()
        api = HubApi()
        if self.cfg.token:
            api.login(self.cfg.token)
        # create_model is idempotent-ish: failures on existing repos are ignored.
        try:
            if self.cfg.repo_type == 'model':
                from modelscope.hub.constants import ModelVisibility  # type: ignore
                api.create_model(
                    self.cfg.repo_id,
                    visibility=ModelVisibility.PRIVATE if self.cfg.private else ModelVisibility.PUBLIC,
                )
            elif self.cfg.repo_type == 'dataset':
                api.create_dataset(self.cfg.repo_id, private=self.cfg.private)
        except Exception:
            pass
        self._login_done = True

    def upload(self, task: UploadTask) -> None:
        self.ensure_repo()
        local = task.local_path
        if not local.exists():
            raise FileNotFoundError(f'upload source missing: {local}')
        if self.cfg.upload_command:
            cmd = shlex_split(self.cfg.upload_command) + [
                self.cfg.repo_id, str(local), task.path_in_repo
            ]
            subprocess.run(cmd, check=True)
            return
        HubApi = self._sdk()
        api = HubApi()
        if self.cfg.token:
            api.login(self.cfg.token)
        kwargs: dict[str, Any] = {
            'repo_id': self.cfg.repo_id,
            'path_in_repo': task.path_in_repo,
            'repo_type': self.cfg.repo_type,
            'commit_message': f'auto-upload {task.kind} step={task.step}',
            'max_workers': self.cfg.max_workers,
        }
        if self.cfg.endpoint:
            kwargs['endpoint'] = self.cfg.endpoint
        if local.is_dir():
            api.upload_folder(folder_path=str(local), **kwargs)
        else:
            api.upload_file(path_or_fileobj=str(local), **kwargs)


def shlex_split(command: str) -> list[str]:
    import shlex
    return shlex.split(command)


class UploadManager:
    """Background FIFO uploader with periodic sweep and exit drain.

    Callbacks ``on_latest`` returns the most recent completed artifact as an
    ``UploadTask`` (or None).  This keeps the manager independent of Saver's
    internals while letting periodic / exit triggers re-upload the newest item.
    """

    def __init__(self, cfg: UploadConfig, uploader: ModelScopeUploader | Any,
                 on_latest: Callable[[], UploadTask | None],
                 on_latest_checkpoint: Callable[[], UploadTask | None] | None = None):
        self.cfg = cfg
        self.uploader = uploader
        self.on_latest = on_latest
        self.on_latest_checkpoint = on_latest_checkpoint
        self._queue: 'queue.Queue[UploadTask | None]' = __import__('queue').Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='auto-upload', daemon=True)
        self._thread.start()
        self._last_done_key: tuple[str, str] | None = None
        self._done_keys: set[tuple[str, str]] = set()
        self._last_periodic = time.monotonic()
        self._hooks_installed = False
        self.install_exit_hooks()

    def install_exit_hooks(self) -> None:
        if self._hooks_installed:
            return
        self._hooks_installed = True
        atexit.register(self.shutdown)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev = signal.getsignal(sig)
                def _handler(signum, frame, _prev=prev):
                    self.shutdown()
                    if callable(_prev):
                        _prev(signum, frame)
                    else:
                        sys.exit(128 + signum)
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass  # signal handlers only allowed in main thread

    def enqueue(self, task: UploadTask, wait: bool = False) -> None:
        key = (task.path_in_repo, task.sha256)
        if key in self._done_keys or key == self._last_done_key:
            return
        self._queue.put(task)
        if wait:
            self._queue.join()

    def maybe_periodic(self) -> None:
        interval = self.cfg.upload_interval_minutes * 60
        if interval <= 0:
            return
        now = time.monotonic()
        if now - self._last_periodic < interval:
            return
        self._last_periodic = now
        task = self.on_latest()
        if task is not None:
            self.enqueue(task)

    def _run(self) -> None:
        import queue as _q
        while True:
            try:
                task = self._queue.get(timeout=0.5)
            except _q.Empty:
                if self._stop.is_set():
                    break
                continue
            if task is None:
                self._queue.task_done()
                break
            key = (task.path_in_repo, task.sha256)
            if key in self._done_keys or key == self._last_done_key:
                self._queue.task_done()
                continue
            try:
                self.uploader.upload(task)
                # Only a DeepSpeed checkpoint (or a model when no checkpoint
                # provider exists) may update latest.json, so --resume always
                # points to a restorable checkpoint rather than a plain model.
                if self.cfg.include_latest_json and (
                    task.kind == 'checkpoint' or self.on_latest_checkpoint is None
                ):
                    self._write_latest(task)
                self._done_keys.add(key)
                self._last_done_key = key
                print(f'[auto-upload] uploaded {task.kind} {task.path_in_repo} (step={task.step})', flush=True)
            except Exception as e:  # noqa: BLE001 - never crash training on upload failure
                print(f'[auto-upload] FAILED {task.path_in_repo}: {type(e).__name__}: {e}', flush=True)
            finally:
                self._queue.task_done()

    def _write_latest(self, task: UploadTask) -> None:
        """Write a small local `latest.json` pointer and upload it too."""
        from tempfile import NamedTemporaryFile
        pointer = {'kind': task.kind, 'path_in_repo': task.path_in_repo,
                   'step': task.step, 'sha256': task.sha256,
                   'created_at': task.created_at}
        with NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(pointer, f, indent=2)
            tmp = Path(f.name)
        try:
            self.uploader.upload(UploadTask(
                local_path=tmp, path_in_repo='latest.json', kind='pointer', step=task.step,
            ))
        finally:
            tmp.unlink(missing_ok=True)

    def shutdown(self, timeout: float = 300.0) -> None:
        """Final drain called at process exit / SIGINT / SIGTERM."""
        if self._stop.is_set():
            return
        # Enqueue newest artifact one last time in case it was written between
        # the last save hook and shutdown.
        try:
            task = self.on_latest()
            if task is not None:
                self.enqueue(task)
            self._queue.join()
        except Exception as e:  # noqa: BLE001
            print(f'[auto-upload] shutdown enqueue failed: {e}', flush=True)
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=timeout)


def build_upload_manager(config: dict[str, Any], args: Any,
                          on_latest: Callable[[], UploadTask | None],
                          on_latest_checkpoint: Callable[[], UploadTask | None] | None = None) -> UploadManager | None:
    cfg = UploadConfig.from_config(config, args)
    if cfg is None:
        return None
    return UploadManager(cfg, ModelScopeUploader(cfg), on_latest, on_latest_checkpoint)


def _latest_artifact(config: dict[str, Any], run_dir: str | Path) -> UploadTask | None:
    """Return the most recently modified completed artifact under output_dir."""
    items = []
    for pattern in ('*/epoch*', '*/step*', '*/global_step*'):
        for p in Path(config['output_dir']).glob(pattern):
            if p.is_dir():
                items.append(p)
    if not items:
        return None
    latest = max(items, key=lambda p: p.stat().st_mtime)
    name = latest.name
    rel = f'{latest.parent.name}/{name}'.lstrip('/')
    step = int(''.join(c for c in name if c.isdigit()) or 0)
    return UploadTask(local_path=latest, path_in_repo=rel,
                      kind='checkpoint' if name.startswith('global_step') else 'model',
                      step=step, sha256=_fingerprint(latest))
