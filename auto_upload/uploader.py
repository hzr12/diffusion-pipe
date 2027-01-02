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
    # DeepSpeed checkpoint dirs have nested files; walk recursively so any
    # changed file (including sub-directories) changes the fingerprint.
    for p in sorted(path.rglob('*'), key=lambda x: str(x.relative_to(path))):
        if p.is_file():
            st = p.stat()
            h.update(f'{p.relative_to(path).as_posix()}:{st.st_size}:{st.st_mtime_ns}\n'.encode())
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
    # How many newest local DeepSpeed checkpoints (global_step*) to keep per
    # run directory.  0/None disables local cleanup.  Old checkpoints are
    # removed only *after* a newer checkpoint has been uploaded successfully.
    keep_local_checkpoints: int = 2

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
        interval = float(tbl.get('upload_interval_minutes', 20.0))
        if args is not None and getattr(args, 'upload_interval', None) is not None:
            interval = float(args.upload_interval)
        return cls(
            repo_id=repo,
            token=token,
            upload_interval_minutes=interval,
            max_workers=int(tbl.get('max_workers', 4)),
            private=bool(tbl.get('private', True)),
            repo_type=str(tbl.get('repo_type', 'model')),
            endpoint=str(tbl.get('endpoint', '')),
            upload_command=str(tbl.get('upload_command', '')),
            include_latest_json=bool(tbl.get('include_latest_json', True)),
            keep_local=bool(tbl.get('keep_local', True)),
            keep_local_checkpoints=int(tbl.get('keep_local_checkpoints', 2)),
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
                try:
                    api.create_dataset(self.cfg.repo_id, private=self.cfg.private)
                except TypeError:
                    # Newer modelscope: create_dataset(dataset_name, namespace, visibility=...)
                    visibility = 1 if self.cfg.private else 5
                    if '/' in self.cfg.repo_id:
                        owner, name = self.cfg.repo_id.split('/', 1)
                        api.create_dataset(name, owner, visibility=visibility)
                    else:
                        api.create_dataset(self.cfg.repo_id, visibility=visibility)
        except Exception as e:  # noqa: BLE001 - repo may already exist; upload reports real errors
            print(f'[auto-upload] create repo {self.cfg.repo_id} ({self.cfg.repo_type}) '
                  f'skipped: {type(e).__name__}: {e}', flush=True)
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
        # Keep kwargs minimal: newer modelscope_hub upload_file does NOT accept
        # max_workers/endpoint (unlike upload_folder); passing them raised
        # TypeError and made latest.json uploads fail every time.
        kwargs: dict[str, Any] = {
            'repo_id': self.cfg.repo_id,
            'path_in_repo': task.path_in_repo,
            'repo_type': self.cfg.repo_type,
            'commit_message': f'auto-upload {task.kind} step={task.step}',
        }
        if local.is_dir():
            # Newer upload_folder accepts max_workers but not endpoint; keep the
            # call to the documented kwargs only.
            folder_kwargs = dict(kwargs, max_workers=self.cfg.max_workers)
            api.upload_folder(folder_path=str(local), **folder_kwargs)
        else:
            try:
                api.upload_file(path_or_fileobj=str(local), **kwargs)
            except TypeError as e:
                # Very old SDK signature compatibility.
                if self.cfg.endpoint or 'unexpected keyword' not in str(e):
                    raise
                api.upload_file(path_or_fileobj=str(local), **{
                    k: v for k, v in kwargs.items() if k != 'repo_type'})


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
        self._current_task: UploadTask | None = None
        self._uploaded_checkpoints: set[Path] = set()
        self._failed_checkpoints: set[Path] = set()
        self._sweep_lock = threading.Lock()
        self._sweep_running = False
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
        # Fingerprinting a model file (sha256) can take seconds: never run the
        # periodic sweep on the training thread.  A single daemon worker does
        # it and enqueues the result into the normal upload FIFO.
        with self._sweep_lock:
            if self._sweep_running:
                return
            self._sweep_running = True

        def _sweep():
            try:
                task = self.on_latest()
                if task is not None:
                    self.enqueue(task)
            except Exception as e:  # noqa: BLE001 - never crash training
                print(f'[auto-upload] periodic sweep failed: {type(e).__name__}: {e}', flush=True)
            finally:
                with self._sweep_lock:
                    self._sweep_running = False
        threading.Thread(target=_sweep, daemon=True, name='auto-upload-sweep').start()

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
            self._current_task = task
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
                if task.kind == 'checkpoint':
                    self._uploaded_checkpoints.add(Path(task.local_path))
                    self._failed_checkpoints.discard(Path(task.local_path))
                print(f'[auto-upload] uploaded {task.kind} {task.path_in_repo} (step={task.step})', flush=True)
                self._cleanup_local_checkpoints(task)
            except Exception as e:  # noqa: BLE001 - never crash training on upload failure
                if task.kind == 'checkpoint':
                    self._failed_checkpoints.add(Path(task.local_path))
                print(f'[auto-upload] FAILED {task.path_in_repo}: {type(e).__name__}: {e}', flush=True)
            finally:
                self._current_task = None
                self._queue.task_done()

    def _pending_local_paths(self) -> set[Path]:
        """Local paths still queued or currently uploading (never delete these)."""
        queued: set[Path] = set()
        with self._queue.mutex:
            for item in self._queue.queue:
                if item is not None:
                    try:
                        queued.add(Path(item.local_path))
                    except Exception:  # noqa: BLE001
                        pass
        if self._current_task is not None:
            queued.add(Path(self._current_task.local_path))
        return queued

    def _cleanup_local_checkpoints(self, task: UploadTask) -> None:
        """Keep only the newest ``keep_local_checkpoints`` local checkpoints.

        Runs in the upload worker after a checkpoint upload (and its
        ``latest.json`` pointer) succeeded.  Only ``global_step*`` directories
        of that run directory are considered; model/epoch directories,
        ``latest``/config files and anything still queued for upload are never
        touched.  The remote repo never loses checkpoints.
        """
        keep = int(getattr(self.cfg, 'keep_local_checkpoints', 0) or 0)
        if task.kind != 'checkpoint' or keep <= 0:
            return
        try:
            local = Path(task.local_path)
            run_dir = local.parent
            if not run_dir.is_dir():
                return
            ckpts = []
            for p in run_dir.iterdir():
                if not p.is_dir() or not p.name.startswith('global_step'):
                    continue
                suffix = p.name[len('global_step'):]
                if suffix.isdigit():
                    ckpts.append((int(suffix), p))
            ckpts.sort(key=lambda x: x[0])
            protected = self._pending_local_paths()
            for step, p in ckpts[:-keep]:
                if p in protected:
                    print(f'[auto-upload] keep local checkpoint {p.name} (still uploading)', flush=True)
                    continue
                if p in self._failed_checkpoints:
                    # Never delete a checkpoint whose upload failed: it may not
                    # exist in the remote repo yet.  It is retried by the
                    # periodic/exit sweep and kept on local disk until then.
                    print(f'[auto-upload] keep local checkpoint {p.name} (upload failed earlier)', flush=True)
                    continue
                if p not in self._uploaded_checkpoints and step >= int(task.step):
                    # Newer than the checkpoint just uploaded & never uploaded
                    # by this process: keep it (disk is safer than data loss).
                    print(f'[auto-upload] keep local checkpoint {p.name} (not uploaded yet)', flush=True)
                    continue
                # Older than the just-uploaded checkpoint: either uploaded in
                # this process, or a leftover from a previous (resumed) run
                # that was already superseded on the remote repo.
                try:
                    shutil.rmtree(p)
                    self._uploaded_checkpoints.discard(p)
                    print(f'[auto-upload] removed old local checkpoint {p} '
                          f'(keep_local_checkpoints={keep})', flush=True)
                except Exception as e:  # noqa: BLE001 - cleanup must never fail training
                    print(f'[auto-upload] local cleanup failed for {p}: {type(e).__name__}: {e}', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'[auto-upload] local cleanup error: {type(e).__name__}: {e}', flush=True)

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

    def _wait_queue_drained(self, deadline: float) -> bool:
        """Wait until all queued uploads finish or the monotonic deadline passes."""
        while self._queue.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def shutdown(self, timeout: float = 300.0) -> None:
        """Final drain called at process exit / SIGINT / SIGTERM.

        Waits at most *timeout* seconds total for queued uploads; a stuck
        network call can no longer hang process exit indefinitely.
        """
        if self._stop.is_set():
            return
        deadline = time.monotonic() + max(0.0, float(timeout))
        # The save hook fingerprints artifacts asynchronously: wait (bounded)
        # for those enqueue tasks so their checkpoints are included in the
        # final drain and not left behind as "not enqueued".
        try:
            import utils.saver as _saver
            _saver.wait_artifact_enqueues(timeout=min(30.0, max(0.0, deadline - time.monotonic())))
        except Exception:  # noqa: BLE001 - optional (tests may stub utils.saver)
            pass
        # Enqueue newest artifact one last time in case it was written between
        # the last save hook and shutdown.
        try:
            task = self.on_latest()
            if task is not None:
                self.enqueue(task)
            if not self._wait_queue_drained(deadline):
                print(f'[auto-upload] shutdown drain timed out after {timeout:.0f}s; '
                      f'some uploads are still in flight', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'[auto-upload] shutdown enqueue failed: {e}', flush=True)
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except Exception:  # noqa: BLE001
            pass
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))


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
