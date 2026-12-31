"""Capture a run's stdout/stderr and upload its log to ModelScope on exit.

Used by ``run.sh`` as::

    python -u -m auto_upload.run_log --log logs/train_xxx.log --config configs/x.toml \
        -- bash run.sh "$@"

The supervisor streams the child's stdout/stderr to the terminal and to
``--log`` in real time, forwards INT/TERM/HUP to the child's process group, and
when the child exits for ANY reason (success, non-zero exit, exception, signal)
appends an exit footer and uploads the log file to
``<repo>/logs/<log filename>``.

Standalone uploader::

    python -m auto_upload.run_log --log logs/train_xxx.log --upload-only

ModelScope repository/token resolution (first match wins):
  * CLI ``--repo`` / environment ``MODELSCOPE_REPO`` / ``[auto_upload] repo_id``
  * environment ``MODELSCOPE_TOKEN`` / ``[auto_upload] token``
Set ``MODELSCOPE_LOG_DIR`` (or ``--remote-dir``) to change the remote directory,
and ``MODELSCOPE_UPLOAD_LOG=0`` to disable uploading (log still written locally).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import os
import shlex
import signal
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass
class LogUploadSettings:
    repo_id: str = ''
    token: str = ''
    repo_type: str = 'model'
    endpoint: str = ''
    private: bool = True
    upload_enabled: bool = True


def _load_auto_upload_table(config_path: str | Path | None) -> dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_file():
        return {}
    try:
        with p.open('rb') as f:
            data = tomllib.load(f)
    except Exception as e:  # noqa: BLE001 - broken/incomplete config must not mask training exit
        print(f'[run-log] WARN: cannot read config {p}: {e}', file=sys.stderr, flush=True)
        return {}
    tbl = data.get('auto_upload', {})
    return tbl if isinstance(tbl, dict) else {}


def resolve_upload_settings(
    config_path: str | Path | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    repo_type: str | None = None,
    endpoint: str | None = None,
    private: bool | None = None,
    upload_enabled: bool | None = None,
) -> LogUploadSettings:
    tbl = _load_auto_upload_table(config_path)
    env_repo = os.environ.get('MODELSCOPE_REPO', '')
    env_token = os.environ.get('MODELSCOPE_TOKEN', '')
    settings = LogUploadSettings(
        repo_id=repo_id or env_repo or str(tbl.get('repo_id', '') or ''),
        token=token or env_token or str(tbl.get('token', '') or ''),
        repo_type=repo_type or str(tbl.get('repo_type', 'model') or 'model'),
        endpoint=endpoint or os.environ.get('MODELSCOPE_ENDPOINT', '')
        or str(tbl.get('endpoint', '') or ''),
        private=bool(tbl.get('private', True)) if private is None else private,
        upload_enabled=(str(os.environ.get('MODELSCOPE_UPLOAD_LOG', '1')).lower()
                        not in ('0', 'false', 'no', 'off'))
        if upload_enabled is None else upload_enabled,
    )
    return settings


def _ensure_repo(api: Any, settings: LogUploadSettings) -> None:
    """Best-effort creation of the target repo (existing repos are left alone)."""
    try:
        from modelscope.hub.constants import ModelVisibility  # type: ignore
        visibility = ModelVisibility.PRIVATE if settings.private else ModelVisibility.PUBLIC
    except Exception:  # noqa: BLE001
        visibility = 1 if settings.private else 5
    try:
        if settings.repo_type == 'dataset':
            try:
                api.create_dataset(settings.repo_id, private=settings.private)
            except TypeError:
                parts = settings.repo_id.split('/', 1)
                if len(parts) == 2:
                    api.create_dataset(parts[1], parts[0], visibility=visibility)
                else:
                    return
        elif hasattr(api, 'create_model'):
            api.create_model(settings.repo_id, visibility=visibility)
    except Exception:  # noqa: BLE001 - repo may already exist; upload reports real errors
        pass


def upload_log_file(
    log_path: str | Path,
    *,
    config_path: str | Path | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    remote_path: str | None = None,
    remote_dir: str | None = None,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> bool:
    """Upload one log file to ModelScope.  Returns True on success.

    Never raises: upload failures are printed and reported as False so that
    the original training exit code is preserved.
    """
    try:
        path = Path(log_path)
        settings = resolve_upload_settings(config_path, repo_id=repo_id, token=token)
        if not settings.upload_enabled:
            print('[run-log] upload disabled by MODELSCOPE_UPLOAD_LOG', flush=True)
            return False
        if not path.is_file():
            print(f'[run-log] log file not found: {path}', file=sys.stderr, flush=True)
            return False
        if not settings.repo_id:
            print(f'[run-log] MODELSCOPE_REPO/--repo not set; log kept locally: {path}',
                  file=sys.stderr, flush=True)
            return False
        rdir = (remote_dir if remote_dir is not None
                else os.environ.get('MODELSCOPE_LOG_DIR', 'logs')).strip('/') or 'logs'
        rpath = remote_path or f'{rdir}/{path.name}'

        last_error: Exception | None = None
        attempts = max(1, int(max_retries))
        for attempt in range(1, attempts + 1):
            try:
                from modelscope.hub.api import HubApi  # type: ignore

                api_kwargs: dict[str, Any] = {}
                try:
                    params = inspect.signature(HubApi.__init__).parameters
                    if 'endpoint' in params and settings.endpoint:
                        api_kwargs['endpoint'] = settings.endpoint
                    if 'timeout' in params:
                        api_kwargs['timeout'] = 90
                    if 'max_retries' in params:
                        api_kwargs['max_retries'] = 2
                except (TypeError, ValueError):
                    params = {}
                if settings.token and 'token' in params:
                    api_kwargs['token'] = settings.token
                api = HubApi(**api_kwargs)
                if settings.token:
                    api.login(settings.token)
                _ensure_repo(api, settings)

                # Keep kwargs minimal: newer modelscope_hub upload_file does NOT
                # accept max_workers/endpoint (unlike upload_folder).
                call_kwargs: dict[str, Any] = {
                    'repo_id': settings.repo_id,
                    'path_or_fileobj': str(path),
                    'path_in_repo': rpath,
                    'commit_message': f'upload run log {path.name}',
                }
                try:
                    api.upload_file(repo_type=settings.repo_type, **call_kwargs)
                except TypeError as e:
                    if 'repo_type' in str(e):
                        api.upload_file(**call_kwargs)
                    else:
                        raise
                print(f'[run-log] uploaded {path.name} -> {settings.repo_id}:{rpath}', flush=True)
                return True
            except Exception as e:  # noqa: BLE001
                last_error = e
                print(f'[run-log] upload attempt {attempt}/{attempts} failed: '
                      f'{type(e).__name__}: {e}', file=sys.stderr, flush=True)
                if attempt < attempts:
                    time.sleep(retry_delay * attempt)
        print(f'[run-log] FAILED to upload log after {attempts} attempts: {last_error}',
              file=sys.stderr, flush=True)
        return False
    except Exception as e:  # noqa: BLE001 - must never break the caller's exit path
        print(f'[run-log] unexpected upload error: {type(e).__name__}: {e}',
              file=sys.stderr, flush=True)
        return False


def _exit_code(rc: int) -> int:
    # POSIX wait status: negative rc means killed by signal N -> 128 + N.
    return 128 + (-rc) if rc < 0 else int(rc)


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec='seconds')


def supervise(
    command: Sequence[str],
    log_path: str | Path,
    *,
    config_path: str | Path | None = None,
    remote_path: str | None = None,
    remote_dir: str | None = None,
    repo_id: str | None = None,
    token: str | None = None,
    upload: bool = True,
    upload_fn: Callable[..., bool] | None = None,
) -> int:
    """Run ``command``, tee its combined output to ``log_path``, upload on exit.

    Returns the child's exit code (128+N when terminated by signal N).
    Signal handlers forward INT/TERM/HUP to the child process group; after the
    child exits the log is closed (all bytes flushed) before uploading.
    """
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        log_file = open(path, 'wb')
    except OSError as e:
        print(f'[run-log] cannot open log file {path}: {e}', file=sys.stderr, flush=True)
        log_file = None

    def _write_log(data: bytes) -> None:
        if log_file is not None:
            try:
                log_file.write(data)
                log_file.flush()
            except OSError:
                pass

    header = (f'[run-log] started {_now_iso()} pid={os.getpid()} '
              f'cmd={shlex.join(str(c) for c in command)}\n').encode('utf-8', 'replace')
    _write_log(header)

    proc: subprocess.Popen[bytes] | None = None
    rc = 1
    received_signals: list[int] = []

    def _forward(signum: int, _frame: Any) -> None:
        received_signals.append(signum)
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == 'posix':
                os.killpg(proc.pid, signum)
            else:
                proc.send_signal(signum)
        except (ProcessLookupError, PermissionError, OSError, ValueError):
            pass

    old_handlers: dict[int, Any] = {}
    sig_names = ('SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK')
    for name in sig_names:
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            old_handlers[sig] = signal.signal(sig, _forward)
        except (ValueError, OSError):
            pass

    stdout_buf = getattr(sys.stdout, 'buffer', None)
    try:
        popen_kwargs: dict[str, Any] = {
            'stdout': subprocess.PIPE,
            'stderr': subprocess.STDOUT,
            'bufsize': 0,
        }
        if os.name == 'posix':
            popen_kwargs['start_new_session'] = True
        proc = subprocess.Popen(list(command), **popen_kwargs)
        assert proc.stdout is not None
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                try:
                    if stdout_buf is not None:
                        stdout_buf.write(chunk)
                        stdout_buf.flush()
                    else:
                        sys.stdout.write(chunk.decode('utf-8', 'replace'))
                        sys.stdout.flush()
                except (BrokenPipeError, OSError):
                    pass
                _write_log(chunk)
            rc = proc.wait()
        finally:
            try:
                proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
    except FileNotFoundError as e:
        msg = f'[run-log] cannot start command: {e}\n'
        print(msg, file=sys.stderr, end='', flush=True)
        _write_log(msg.encode())
        rc = 127
    except Exception as e:  # noqa: BLE001
        msg = f'[run-log] supervisor error: {type(e).__name__}: {e}\n'
        print(msg, file=sys.stderr, end='', flush=True)
        _write_log(msg.encode())
        rc = 1
    finally:
        for sig, old in old_handlers.items():
            try:
                signal.signal(sig, old)
            except (ValueError, OSError):
                pass

    exit_code = _exit_code(rc)
    sig_part = ''
    if received_signals:
        sig_part = ' signals=' + ','.join(
            signal.Signals(s).name if hasattr(signal, 'Signals') else str(s)
            for s in received_signals
        )
    footer = (f'\n[run-log] finished {_now_iso()} exit_code={exit_code}'
              f'{" status=success" if exit_code == 0 else " status=failed"}{sig_part}\n')
    _write_log(footer.encode('utf-8', 'replace'))
    if log_file is not None:
        try:
            log_file.close()
        except OSError:
            pass
    try:
        print(footer.strip(), flush=True)
    except (BrokenPipeError, OSError):
        pass

    if upload:
        fn = upload_fn or upload_log_file
        try:
            fn(path, config_path=config_path, remote_path=remote_path,
               remote_dir=remote_dir, repo_id=repo_id, token=token)
        except Exception as e:  # noqa: BLE001
            print(f'[run-log] log upload error: {type(e).__name__}: {e}',
                  file=sys.stderr, flush=True)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Stream command output to a log file and upload it to ModelScope on exit.')
    parser.add_argument('--log', required=True, help='local log file path')
    parser.add_argument('--config', default=None, help='training TOML containing [auto_upload]')
    parser.add_argument('--remote-path', default=None, help='exact path inside the ModelScope repo')
    parser.add_argument('--remote-dir', default=None, help='remote directory (default: logs)')
    parser.add_argument('--repo', default=None, help='ModelScope repo id override')
    parser.add_argument('--no-upload', action='store_true', help='do not upload the log')
    parser.add_argument('--upload-only', action='store_true',
                        help='upload an existing --log file instead of running a command')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == '--':
        command = command[1:]

    if args.upload_only or not command:
        ok = upload_log_file(
            args.log, config_path=args.config, repo_id=args.repo,
            remote_path=args.remote_path, remote_dir=args.remote_dir,
        )
        return 0 if ok else 1

    return supervise(
        command, args.log, config_path=args.config,
        remote_path=args.remote_path, remote_dir=args.remote_dir,
        repo_id=args.repo, upload=not args.no_upload,
    )


if __name__ == '__main__':
    raise SystemExit(main())
