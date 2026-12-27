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
                        token: str = ''):
    from modelscope.hub.snapshot_download import snapshot_download  # type: ignore
    kwargs: dict[str, Any] = {'repo_id': repo_id, 'local_dir': str(local_dir)}
    if allow_patterns:
        kwargs['allow_patterns'] = allow_patterns
    if token:
        kwargs['token'] = token
    return snapshot_download(**kwargs)


def read_latest_json(repo_id: str, token: str = '') -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _snapshot_download(repo_id, Path(tmp), allow_patterns=['latest.json'], token=token)
            p = Path(tmp) / 'latest.json'
            if p.exists():
                return json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:  # noqa: BLE001
            print(f'[resume] no latest.json: {type(e).__name__}: {e}', flush=True)
    return None


def download_checkpoint(repo_id: str, path_in_repo: str, output_dir: Path,
                        token: str = '') -> Path | None:
    """Download `path_in_repo` directory from ModelScope into `output_dir/<run>/<name>`.

    Returns the run directory name (to pass to `--resume_from_checkpoint`) or None
    if nothing could be downloaded.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parts = [p for p in path_in_repo.strip('/').split('/') if p]
    if len(parts) < 2:
        print(f'[resume] unexpected path_in_repo: {path_in_repo}', flush=True)
        return None
    run_name, item_name = parts[0], parts[1]
    target = output_dir / run_name / item_name
    marker = target / '.ms_resume_complete'
    if marker.exists() and target.is_dir():
        print(f'[resume] already present: {target}', flush=True)
        return run_name

    token = token or os.environ.get('MODELSCOPE_TOKEN', '')
    cmd_env = os.environ.get('MODELSCOPE_RESUME_CMD', '')
    if cmd_env:
        cmd = [w.format(repo=repo_id, path=path_in_repo, dst=str(target))
               for w in __import__('shlex').split(cmd_env)]
        print(f'[resume] running: {" ".join(cmd)}', flush=True)
        subprocess.run(cmd, check=True)
    else:
        prefix = '/'.join(parts[:2])
        # Download only the uploaded artifact subtree (and latest.json), zero extra files.
        _snapshot_download(repo_id, output_dir / run_name,
                           allow_patterns=[f'{prefix}/*', f'{prefix}/**/*', 'latest.json'],
                           token=token)
    if not target.is_dir():
        # If uploaded as a single file (LoRA safetensors), nothing to resume from.
        print(f'[resume] no directory at {target}', flush=True)
        return None
    # DeepSpeed expects its checkpoint files directly at `output_dir/<run>/`.
    # When the uploaded artifact is `<run>/global_stepN`, move the files up one
    # level (move instead of symlink: Windows may deny symlink creation, and
    # move works cleanly on Linux/ROCm too).
    run_dir = output_dir / run_name
    ds_marker = target / 'latest'
    if item_name.startswith('global_step') or ds_marker.exists():
        if not (run_dir / 'latest').exists():
            for child in target.iterdir():
                dest = run_dir / child.name
                if dest.exists() or dest.is_symlink():
                    continue
                child.replace(dest)
            try:
                target.rmdir()
            except OSError:
                pass
            print(f'[resume] moved DeepSpeed checkpoint into {run_dir}', flush=True)
            marker = run_dir / '.ms_resume_complete'
    marker.write_text(f'{repo_id}/{path_in_repo}\n', encoding='utf-8')
    print(f'[resume] ready: {target} -> --resume_from_checkpoint {run_name}', flush=True)
    return run_name


def auto_resume(repo_id: str, output_dir: Path, token: str = '') -> str | None:
    latest = read_latest_json(repo_id, token)
    if not latest or not latest.get('path_in_repo'):
        print(f'[resume] no latest.json in {repo_id}; starting fresh', flush=True)
        return None
    return download_checkpoint(repo_id, latest['path_in_repo'], output_dir, token)


if __name__ == '__main__':
    repo = os.environ.get('MODELSCOPE_REPO', '')
    out = Path(os.environ.get('OUTPUT_DIR', './output'))
    if not repo:
        print('MODELSCOPE_REPO not set', file=sys.stderr)
        sys.exit(1)
    name = auto_resume(repo, out)
    if name:
        print(name)
