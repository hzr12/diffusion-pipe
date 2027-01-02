# Automatic ModelScope upload & process-exit flush

This fork adds background uploading of every checkpoint and saved model to
ModelScope. It is standalone (no other project dependency) and never blocks
the training loop.

## Configuration

In the **main training TOML**:

```toml
[auto_upload]
repo_id = 'your-name/your-private-repo'   # or MODELSCOPE_REPO / --upload_repo
token = 'ms-xxxx'                         # or MODELSCOPE_TOKEN (recommended)
upload_interval_minutes = 20              # periodic sweep (default 20)
private = true                            # create repo as private if missing
max_workers = 4
keep_local_checkpoints = 2                # keep only newest N global_step* per run (0 = keep all)
# upload_command = 'ms upload'             # optional custom CLI alternative
```

Environment overrides: `MODELSCOPE_REPO`, `MODELSCOPE_TOKEN`, `HF_ENDPOINT`
(not used by uploads), and CLI `--upload_repo <id>` / `--upload_interval <min>`.

Install the official SDK with `pip install modelscope` (or `modelscope-hub`), or
set `upload_command` to any CLI accepting `<repo_id> <local_path> <path_in_repo>`.

## Triggers

1. **Every save**: `Saver.save_checkpoint()` (`checkpoint_every_n_minutes`,
   `checkpoint_every_n_epochs`, `save`/`save_quit` signal files) and
   `Saver.save_model()` (`save_every_n_epochs`, `save_every_n_steps`, final model)
   enqueue that directory once (deduplicated by path + `model.safetensors` sha256).
2. **Periodic**: every `upload_interval_minutes`, the latest completed artifact is
   enqueued even if no new save happened (also deduplicated).
3. **Process exit**: normal training completion, `save_quit`, `sys.exit()`,
   SIGINT (Ctrl+C) and SIGTERM call `UploadManager.shutdown()` which enqueues
   the newest artifact and **synchronously waits** for the FIFO queue to drain
   (up to 300s) before the process terminates.  Upload errors are logged and
   never crash training.

A small `latest.json` pointer is also uploaded after each successful artifact,
containing `kind`, `path_in_repo`, `step`, `sha256`, `created_at`.

Deduplication uses `_fingerprint()` (sha256 of `model.safetensors` when present,
otherwise size+mtime digest of the directory), so identical DeepSpeed
`global_stepN` checkpoints are **not** uploaded repeatedly by the save hook,
periodic sweep and exit drain. `latest.json` is only updated when a
**DeepSpeed checkpoint** (`kind='checkpoint'`) finishes uploading, so
`--resume` always restores optimizer/scheduler state rather than a plain model.

## Resume from ModelScope (automatic by default)

`auto_upload/resume.py` reads `latest.json` from `MODELSCOPE_REPO` via
`modelscope.hub.snapshot_download` (with `allow_patterns`, so `latest.json` is
fetched first and only the referenced checkpoint subtree is downloaded),
recreates DeepSpeed's layout (`output_dir/<run>/latest` pointer +
`output_dir/<run>/global_stepN/...`) and passes `--resume_from_checkpoint <run>`
to `train.py`.

`./run.sh` now **automatically checks ModelScope on every start** (when
`MODELSCOPE_REPO` is set and no `--steps` smoke run / `--fresh` is requested):
if a `latest.json` exists the newest checkpoint is downloaded and training
continues from it; if none exists (first run) or the check/download fails
transiently, a warning is printed and training starts from scratch. `AUTO_RESUME=0`
disables the automatic check. `--resume` forces it (and exits on error);
`--fresh` ignores remote checkpoints and starts from zero.

When the local directory of the same run already contains checkpoints (e.g. a
previous resume left newer `global_stepN` dirs), the newest local one is used
even if remote `latest.json` points to an older step.

You can override the downloader via `MODELSCOPE_RESUME_CMD` (e.g. `modelscope download
--model {repo} {path} --local_dir {dst}`). Dataset-type repos are supported via
`MODELSCOPE_REPO_TYPE=dataset`. Diagnostics go to stderr, so
`python -m auto_upload.resume` prints only the run name on stdout.

Saved checkpoints include a copy of the training config; secret values
(`token`, `api_key`, `secret`, `password`) are blanked in that copy.

## Notes

- Only rank 0 enqueues uploads; in multi-GPU runs the save barriers in `Saver`
  already ensure `save_dir` is complete before `_notify_upload()` is called.
- **Local retention**: `keep_local_checkpoints = 2` (default) keeps only the
  two newest `global_step*` directories of the run on local disk. Cleanup runs
  in the upload worker **after** a checkpoint upload and its `latest.json`
  pointer succeeded, and never deletes a checkpoint that is still queued /
  uploading or has not been uploaded successfully. Remote history is untouched.
  `epoch*` model dirs, `latest`, configs are not deleted. Set `0` to keep all.
- Uploads are fully asynchronous: periodic sweeps and the sha256 fingerprinting
  of saved artifacts run on background threads, and the ModelScope upload
  itself runs in the dedicated upload worker. Only process-exit drain waits for
  the queue (bounded by `shutdown(timeout=300)`), and `save_quit`/SIGTERM are
  handled by the same mechanism.
- ModelScope auto-creates a missing repo as public when using the CLI; this
  module calls `create_model(..., visibility=PRIVATE)` when `private = true`.

## Run log upload on exit (any status)

`run.sh` wraps the whole run with `auto_upload.run_log`: stdout/stderr are
streamed to `logs/run_<YYYYMMDD_HHMMSS>_<pid>.log` in real time, and when the
run exits — success, training error, `die()`/`set -e` failure, Ctrl+C,
SIGTERM/HUP, or even if the command cannot be started — a footer
`[run-log] finished ... exit_code=N status=success|failed signals=...` is
appended and the complete log is uploaded to `<MODELSCOPE_REPO>:logs/<file>.log`.
Upload failure is logged but never changes the training exit code. No extra
config is required: repo/token come from `MODELSCOPE_REPO` / `MODELSCOPE_TOKEN`
(or `[auto_upload]` in the training TOML).

Manual usage:

```bash
python -u -m auto_upload.run_log --log logs/run_x.log --config configs/anima_fft.toml -- bash run.sh
python -m auto_upload.run_log --log logs/run_x.log --upload-only   # re-upload an existing log
```

Environment: `MODELSCOPE_LOG_DIR` (remote dir, default `logs`),
`MODELSCOPE_UPLOAD_LOG=0` (disable upload, keep local log), `RUN_LOG`
(override local path). Logs are uploaded as separate commits to the same
ModelScope repo; they do NOT update `latest.json` (checkpoint pointer).
