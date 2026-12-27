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

## Resume from ModelScope (`./run.sh --resume`)

`auto_upload/resume.py` reads `latest.json` from `MODELSCOPE_REPO` via
`modelscope.hub.snapshot_download` (with `allow_patterns`, so `latest.json` is
fetched first and only the referenced checkpoint subtree is downloaded), moves
DeepSpeed's `global_stepN` contents into `output_dir/<run>/`, and passes
`--resume_from_checkpoint <run>` to `train.py`. If no `latest.json` exists,
training starts from scratch. You can override the downloader via
`MODELSCOPE_RESUME_CMD` (e.g. `modelscope download --model {repo} {path} --local_dir {dst}`).

## Notes

- Only rank 0 enqueues uploads; in multi-GPU runs the save barriers in `Saver`
  already ensure `save_dir` is complete before `_notify_upload()` is called.
- `auto_upload` does not delete local checkpoints. On a small ephemeral disk,
  delete old `global_step*` / `epoch*` directories only after seeing
  `[auto-upload] uploaded ...` in the log.
- ModelScope auto-creates a missing repo as public when using the CLI; this
  module calls `create_model(..., visibility=PRIVATE)` when `private = true`.
