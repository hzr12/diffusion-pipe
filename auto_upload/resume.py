"""Download the latest checkpoint from a ModelScope repo into local output_dir.

Reads `latest.json` (written by auto_upload after a successful upload), downloads
the referenced checkpoint/model directory, and returns a `resume_from_checkpoint`
argument suitable for train.py (the run directory name under output_dir).

Standalone; uses the official `modelscope` SDK (`modelscope.hub.api.HubApi`) or
`modelscope download` CLI. No dependency on any other project.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _hub():
    try:
        from modelscope.hub.api import HubApi  # type: ignore
    except ImportError as e:
        raise RuntimeError('pip install modelscope (or use MODELSCOPE_RESUME_CMD)') from e
    api = HubApi()
    token = os.environ.get('MODELSCOPE_TOKEN', '')
    if token:
        api.login(token)
    return api


def _snapshot_download(repo_id: str, local_dir: Path, allow_patterns: list[str] | None = None,
                        token: str = '', repo_type: str | None = None):
    from modelscope.hub.snapshot_download import snapshot_download  # type: ignore
    kwargs: dict[str, Any] = {'repo_id': repo_id, 'local_dir': str(local_dir)}
    if allow_patterns:
        kwargs['allow_patterns'] = allow_patterns
    if token:
        kwargs['token'] = token
    if repo_type:
        kwargs['repo_type'] = repo_type
    return snapshot_download(**kwargs)


def read_latest_json(repo_id: str, token: str = '', repo_type: str | None = None) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _snapshot_download(repo_id, Path(tmp), allow_patterns=['latest.json'], token=token,
                               repo_type=repo_type)
            p = Path(tmp) / 'latest.json'
            if p.exists():
                return json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:  # noqa: BLE001
            print(f'[resume] no latest.json: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
    return None


def download_checkpoint(repo_id: str, path_in_repo: str, output_dir: Path,
                        token: str = '', repo_type: str | None = None) -> str | None:
    """Download `path_in_repo` checkpoint dir into `output_dir/<run>/<name>`.

    Recreates the DeepSpeed layout train.py expects under
    ``output_dir/<run>/``::

        <run>/latest                 # contains the checkpoint tag (e.g. global_step10)
        <run>/global_step10/...      # model/optimizer states

    Returns the run directory name (to pass to ``--resume_from_checkpoint``)
    or None if nothing could be downloaded.  Diagnostics go to stderr only.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parts = [p for p in str(path_in_repo).strip('/').split('/') if p]
    if len(parts) < 2:
        print(f'[resume] unexpected path_in_repo: {path_in_repo}', file=sys.stderr, flush=True)
        return None
    run_name, item_name = parts[0], parts[1]
    run_dir = output_dir / run_name
    target = run_dir / item_name
    marker = run_dir / '.ms_resume_complete'
    if marker.exists() and target.is_dir():
        print(f'[resume] already present: {target}', file=sys.stderr, flush=True)
        # The downloaded checkpoint may be several steps behind the remote
        # latest.json (a new step was uploaded while this machine was down).
        # Resume from the newest *local* global_step* of that run instead.
        local_steps = sorted(
            (int(p.name[len('global_step'):]), p.name)
            for p in run_dir.iterdir()
            if p.is_dir() and p.name.startswith('global_step')
            and p.name[len('global_step'):].isdigit())
        chosen = item_name
        if local_steps and local_steps[-1][1] != item_name:
            chosen = local_steps[-1][1]
            latest = run_dir / 'latest'
            old = latest.read_text(encoding='utf-8').strip() if latest.exists() else ''
            if old != chosen:
                latest.write_text(chosen, encoding='utf-8')
            print(f'[resume] using newer local checkpoint {chosen} (remote latest.json -> {item_name})',
                  file=sys.stderr, flush=True)
        return run_name

    token = token or os.environ.get('MODELSCOPE_TOKEN', '')
    cmd_env = os.environ.get('MODELSCOPE_RESUME_CMD', '')
    if cmd_env:
        cmd = [w.format(repo=repo_id, path=path_in_repo, dst=str(target))
               for w in __import__('shlex').split(cmd_env)]
        print(f'[resume] running: {" ".join(cmd)}', file=sys.stderr, flush=True)
        subprocess.run(cmd, check=True)
    else:
        prefix = '/'.join(parts[:2])
        # local_dir=output_dir keeps the repo-relative layout:
        #   output_dir/<run_name>/<item_name>/...
        _snapshot_download(repo_id, output_dir,
                           allow_patterns=[f'{prefix}/*', f'{prefix}/**/*'],
                           token=token, repo_type=repo_type)
    if not target.is_dir():
        # LoRA safetensors / plain models are uploaded as files, not restorable checkpoints.
        print(f'[resume] no directory at {target}', file=sys.stderr, flush=True)
        return None

    if item_name.startswith('global_step') or (target / 'latest').exists():
        # DeepSpeed's engine.load_checkpoint(run_dir) reads <run_dir>/latest
        # (the tag) and then <run_dir>/<tag>/... .  The saver uploads only the
        # tag directory, so reconstruct the pointer file here.  Keep the
        # checkpoint directory name intact (do NOT move its contents up).
        latest = run_dir / 'latest'
        if not latest.exists():
            latest.write_text(item_name, encoding='utf-8')
            print(f'[resume] wrote {latest} -> {item_name}', file=sys.stderr, flush=True)
    marker.write_text(f'{repo_id}/{path_in_repo}\n', encoding='utf-8')
    print(f'[resume] ready: {run_dir} -> --resume_from_checkpoint {run_name}', file=sys.stderr, flush=True)
    return run_name


def auto_resume(repo_id: str, output_dir: Path, token: str = '',
                repo_type: str | None = None) -> str | None:
    """Best-effort automatic resume: any failure -> None (train from scratch).

    Called by run.sh by default on every start.  Network/API errors while
    looking up ``latest.json`` or downloading the checkpoint are logged to
    stderr and must not abort the launch (the run starts from step 0 instead).
    """
    last = None
    for attempt in range(3):
        try:
            latest = read_latest_json(repo_id, token, repo_type=repo_type)
            if not latest or not latest.get('path_in_repo'):
                print(f'[resume] no latest.json in {repo_id}; starting fresh', file=sys.stderr, flush=True)
                return None
            return download_checkpoint(repo_id, latest['path_in_repo'], output_dir, token,
                                       repo_type=repo_type)
        except Exception as e:  # noqa: BLE001 - never block training start
            last = e
            print(f'[resume] attempt {attempt + 1} failed: {type(e).__name__}: {e}',
                  file=sys.stderr, flush=True)
            if attempt < 2:
                import time as _time
                _time.sleep(2 * (attempt + 1))
    print(f'[resume] could not resume from {repo_id} ({type(last).__name__}: {last}); '
          f'starting fresh', file=sys.stderr, flush=True)
    return None


if __name__ == '__main__':
    repo = os.environ.get('MODELSCOPE_REPO', '')
    out = Path(os.environ.get('OUTPUT_DIR', './output'))
    if not repo:
        print('MODELSCOPE_REPO not set', file=sys.stderr)
        sys.exit(1)
    name = auto_resume(repo, out, repo_type=os.environ.get('MODELSCOPE_REPO_TYPE', 'model'))
    if name:
        print(name)
