"""CPU-only tests for auto_upload.run_log (run log capture + exit upload)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

REPO = str(Path(__file__).resolve().parents[1])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import auto_upload.run_log as rl


def _child(script: str) -> list[str]:
    return [sys.executable, '-c', script]


def test_supervise_success_tees_and_uploads(tmp_path):
    log = tmp_path / 'logs' / 'run_ok.log'
    uploads = []

    def fake_upload(path, **kwargs):
        uploads.append((Path(path), Path(path).read_bytes(), kwargs))
        return True

    rc = rl.supervise(
        _child("import sys; print('hello-out', flush=True); print('hello-err', file=sys.stderr, flush=True)"),
        log, upload_fn=fake_upload,
    )
    assert rc == 0
    assert len(uploads) == 1
    uploaded_path, data, _ = uploads[0]
    assert uploaded_path == log
    text = log.read_text(encoding='utf-8')
    assert data == log.read_bytes()
    assert 'hello-out' in text and 'hello-err' in text
    assert '[run-log] started' in text
    assert 'exit_code=0' in text and 'status=success' in text


def test_supervise_nonzero_exit_still_uploads(tmp_path):
    log = tmp_path / 'run_fail.log'
    uploads = []
    rc = rl.supervise(
        _child("import sys; print('boom', flush=True); sys.exit(3)"),
        log, upload_fn=lambda p, **k: uploads.append(p) or True,
    )
    assert rc == 3
    assert len(uploads) == 1
    text = log.read_text(encoding='utf-8')
    assert 'boom' in text
    assert 'exit_code=3' in text and 'status=failed' in text


def test_supervise_cannot_start_command_still_logs_and_uploads(tmp_path):
    log = tmp_path / 'run_missing.log'
    uploads = []
    rc = rl.supervise(
        [str(tmp_path / 'definitely-not-a-real-binary-xyz')],
        log, upload_fn=lambda p, **k: uploads.append(p) or True,
    )
    assert rc == 127
    assert len(uploads) == 1
    text = log.read_text(encoding='utf-8')
    assert 'cannot start command' in text and 'exit_code=127' in text


def test_supervise_upload_failure_does_not_change_exit_code(tmp_path):
    log = tmp_path / 'run_upload_raise.log'

    def bad_upload(path, **kwargs):
        raise RuntimeError('network down')

    rc = rl.supervise(_child("print('ok', flush=True)"), log, upload_fn=bad_upload)
    assert rc == 0
    assert 'exit_code=0' in log.read_text(encoding='utf-8')


def test_resolve_upload_settings_precedence(tmp_path, monkeypatch):
    cfg = tmp_path / 'train.toml'
    cfg.write_text(
        "[auto_upload]\nrepo_id = 'cfg/repo'\ntoken = 'cfg-token'\nprivate = false\n"
        "repo_type = 'model'\n", encoding='utf-8')
    monkeypatch.delenv('MODELSCOPE_REPO', raising=False)
    monkeypatch.delenv('MODELSCOPE_TOKEN', raising=False)
    monkeypatch.setenv('MODELSCOPE_UPLOAD_LOG', '1')
    s = rl.resolve_upload_settings(cfg)
    assert s.repo_id == 'cfg/repo' and s.token == 'cfg-token'
    assert s.private is False and s.upload_enabled is True

    monkeypatch.setenv('MODELSCOPE_REPO', 'env/repo')
    monkeypatch.setenv('MODELSCOPE_TOKEN', 'env-token')
    s = rl.resolve_upload_settings(cfg)
    assert s.repo_id == 'env/repo' and s.token == 'env-token'
    s = rl.resolve_upload_settings(cfg, repo_id='cli/repo', token='cli-token')
    assert s.repo_id == 'cli/repo' and s.token == 'cli-token'

    monkeypatch.setenv('MODELSCOPE_UPLOAD_LOG', '0')
    assert rl.resolve_upload_settings(cfg).upload_enabled is False


def test_upload_log_file_with_fake_modelscope(tmp_path, monkeypatch):
    log = tmp_path / 'run_20260101_000000_1.log'
    log.write_text('line1\n', encoding='utf-8')
    calls = []

    class FakeHubApi:
        def __init__(self, **kwargs):
            calls.append(('init', kwargs))

        def login(self, token):
            calls.append(('login', token))

        def create_model(self, repo_id, **kwargs):
            calls.append(('create_model', repo_id, kwargs))
            return 'ok'

        def upload_file(self, **kwargs):
            calls.append(('upload_file', kwargs))
            return {'ok': True}

    fake_hub = types.ModuleType('modelscope.hub.api')
    fake_hub.HubApi = FakeHubApi
    fake_ms = types.ModuleType('modelscope')
    fake_hub_pkg = types.ModuleType('modelscope.hub')
    fake_hub_pkg.api = fake_hub
    fake_ms.hub = fake_hub_pkg
    monkeypatch.setitem(sys.modules, 'modelscope', fake_ms)
    monkeypatch.setitem(sys.modules, 'modelscope.hub', fake_hub_pkg)
    monkeypatch.setitem(sys.modules, 'modelscope.hub.api', fake_hub)

    monkeypatch.setenv('MODELSCOPE_REPO', 'owner/repo')
    monkeypatch.setenv('MODELSCOPE_TOKEN', 'tok')
    monkeypatch.delenv('MODELSCOPE_LOG_DIR', raising=False)
    monkeypatch.setenv('MODELSCOPE_UPLOAD_LOG', '1')
    ok = rl.upload_log_file(log, max_retries=1)
    assert ok is True
    uploads = [c for c in calls if c[0] == 'upload_file']
    assert len(uploads) == 1
    kw = uploads[0][1]
    assert kw['repo_id'] == 'owner/repo'
    assert kw['path_in_repo'] == f'logs/{log.name}'
    assert kw['path_or_fileobj'] == str(log)
    assert kw.get('repo_type') == 'model'
    assert 'max_workers' not in kw and 'endpoint' not in kw

    # remote_dir override
    calls.clear()
    monkeypatch.setenv('MODELSCOPE_LOG_DIR', 'run_logs/abc')
    assert rl.upload_log_file(log, max_retries=1) is True
    kw = [c for c in calls if c[0] == 'upload_file'][0][1]
    assert kw['path_in_repo'] == f'run_logs/abc/{log.name}'


def test_upload_log_file_failure_is_reported_not_raised(tmp_path, monkeypatch):
    log = tmp_path / 'run.log'
    log.write_text('x', encoding='utf-8')

    class BadHubApi:
        def __init__(self, **kwargs):
            pass

        def login(self, token):
            pass

        def create_model(self, repo_id, **kwargs):
            return 'ok'

        def upload_file(self, **kwargs):
            raise RuntimeError('boom')

    fake_hub = types.ModuleType('modelscope.hub.api')
    fake_hub.HubApi = BadHubApi
    monkeypatch.setitem(sys.modules, 'modelscope', types.ModuleType('modelscope'))
    monkeypatch.setitem(sys.modules, 'modelscope.hub', types.ModuleType('modelscope.hub'))
    monkeypatch.setitem(sys.modules, 'modelscope.hub.api', fake_hub)
    monkeypatch.setenv('MODELSCOPE_REPO', 'owner/repo')
    monkeypatch.setenv('MODELSCOPE_TOKEN', 'tok')
    assert rl.upload_log_file(log, max_retries=2, retry_delay=0) is False

    # disabled / missing repo / missing file all return False without raising
    monkeypatch.setenv('MODELSCOPE_UPLOAD_LOG', '0')
    assert rl.upload_log_file(log) is False
    monkeypatch.setenv('MODELSCOPE_UPLOAD_LOG', '1')
    monkeypatch.delenv('MODELSCOPE_REPO', raising=False)
    assert rl.upload_log_file(log, max_retries=1) is False
    monkeypatch.setenv('MODELSCOPE_REPO', 'owner/repo')
    assert rl.upload_log_file(tmp_path / 'no_such.log', max_retries=1) is False


def test_cli_upload_only_and_command_mode(tmp_path, monkeypatch):
    log = tmp_path / 'cli.log'
    uploads = []
    monkeypatch.setattr(rl, 'upload_log_file',
                        lambda path, **kw: uploads.append((Path(path), kw)) or True)
    rc = rl.main(['--log', str(log), '--upload-only', '--repo', 'a/b'])
    assert rc == 0 and uploads and uploads[0][0] == log

    uploads.clear()
    rc = rl.main(['--log', str(log), '--repo', 'a/b', '--',
                  sys.executable, '-c', "import sys; print('cli-child'); sys.exit(4)"])
    assert rc == 4
    assert len(uploads) == 1 and uploads[0][1]['repo_id'] == 'a/b'
    assert 'cli-child' in log.read_text(encoding='utf-8')
    assert 'exit_code=4' in log.read_text(encoding='utf-8')


@pytest.mark.skipif(os.name != 'posix', reason='POSIX signal semantics only')
def test_supervise_forwards_sigterm_and_uploads(tmp_path):
    log = tmp_path / 'sig.log'
    out = tmp_path / 'done'
    marker = tmp_path / 'uploaded'
    helper = tmp_path / 'helper.py'
    helper.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {REPO!r})\n"
        "from auto_upload import run_log as rl\n"
        f"def up(path, **kw):\n    Path({str(marker)!r}).write_text(Path(path).read_text())\n    return True\n"
        "rl.supervise([sys.executable, '-u', '-c', \"import time; print('ready', flush=True); time.sleep(60)\"],\n"
        f"             {str(log)!r}, upload_fn=up)\n"
        f"Path({str(out)!r}).write_text('done')\n",
        encoding='utf-8')
    proc = subprocess.Popen([sys.executable, str(helper)])
    deadline = time.time() + 20
    while time.time() < deadline and not (log.exists() and 'ready' in log.read_text(encoding='utf-8')):
        time.sleep(0.1)
    assert log.exists() and 'ready' in log.read_text(encoding='utf-8')
    proc.terminate()
    proc.wait(timeout=30)
    deadline = time.time() + 20
    while time.time() < deadline and not marker.exists():
        time.sleep(0.1)
    assert out.exists(), 'supervisor did not survive SIGTERM handling'
    text = marker.read_text(encoding='utf-8')
    assert 'signals=SIGTERM' in text and 'exit_code=143' in text and 'ready' in text
