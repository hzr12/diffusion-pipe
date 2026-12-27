# Form-B: Lazy Bounded LRU Caching

This fork adds **Form-B (lazy LRU caching)** to `tdrussell/diffusion-pipe`: VAE
latents and text embeddings are computed on demand (never pre-cached for the
whole dataset) and kept in a bounded on-disk SQLite+file LRU.  Disk usage is
constant (`max_size_gb`), so a virtually unbounded sample source can be trained
on a small workspace disk.

Also included: [`lazy_cache.booru_live`](../lazy_cache/booru_live.py), a
**standalone** `SampleSource` that streams `danbooru2026` / `gelbooru2026`
metadata parquet + image tar shards over HTTP Range (inspired by the
`live_index.py` / `live_stream.py` pattern, with zero dependency on
YunHui-anime). It also streams `RicemanT/booru-essence-2026-tars` tar
triples (`<md5>.png/.json/.txt`) for natural-language captions with strict
per-sample `nl_ratio = 0.35` and `nl_e621_ratio = 0.15` mixing.
See `examples/lazy_booru_dataset.toml`.

## How it differs from upstream

| | Upstream | `--lazy_cache` |
|---|---|---|
| Pre-caching | `DatasetManager.cache()` encodes every sample before step 1 | No pre-caching; step 1 starts immediately |
| Disk | ~1 MB/sample @1024² (latent + text embeddings) | Fixed budget, e.g. 5 GB |
| VAE / text encoders | Unloaded or moved to meta after caching | Kept loaded in the main process for on-demand encoding |
| DataLoader workers | 1 | Forced to 0 (CUDA in forked worker is unsafe) |
| Source | `[[directory]]` local image + `.txt` | `[source]` plugin (built-in `local` + custom streaming plugins) |

## Usage

1. Main TOML (e.g. `my_train.toml`):
   ```toml
   dataset = 'examples/lazy_cache_dataset.toml'
   # ... rest of your normal training config (model / adapter / optimizer) ...
   ```
2. Dataset TOML: see `examples/lazy_cache_dataset.toml`.
3. Launch:
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" \
   deepspeed --num_gpus=1 train.py --deepspeed --lazy_cache --config my_train.toml \
       --i_know_what_i_am_doing
   ```
   (`--i_know_what_i_am_doing` skips upstream's `len(resolutions) > 3` guard, which
   is designed around pre-caching.)

## Writing a streaming `[source]` plugin

Add a Python module implementing `lazy_cache.source.SampleSource`:

```python
from lazy_cache.source import Sample, SampleSource

class BooruStreamSource(SampleSource):
    name = 'booru_stream'
    def __len__(self): ...        # virtual length (can be large)
    def __iter__(self): ...      # yield Sample(ref, caption, width, height, frames)
    def get(self, index: int) -> Sample: ...
    def open_media(self, ref: str): ...  # return a PIL Image

def build_source(config: dict) -> SampleSource:
    return BooruStreamSource(config)
```

Then set `[source] plugin = 'my_pkg.booru_stream:build_source'` (or register
with `lazy_cache.source.register_source('booru_stream', build_source)` and use
`plugin = 'booru_stream'`).  `ref` is an opaque string passed back to
`open_media()`, so HTTP Range / tar / WebDataset readers fit naturally.

If your `Sample` provides `width`, `height`, `frames`, the dataset does not need
to download the image just to compute buckets; otherwise `open_media()` is called
once during bucket assignment at startup.

## Caveats

- **Hit rate**: with a virtual stream larger than the LRU capacity, random-access
  epochs miss often.  Form B trades disk for VRAM + on-demand VAE/TE compute;
  for a fixed finite dataset (e.g. 10k–30k samples), Form A pre-caching is faster.
- **VAE / TE stay loaded**: they share VRAM with the diffusion model.  On a
  48GB GPU with Anima bf16 full fine-tuning this is usually fine (~1.4GB extra),
  but on 24GB cards consider reducing resolution or using LoRA.
- **Reusing upstream cache logic**: bucket geometry (`resolutions`, `min_ar`,
  `max_ar`, `num_ar_buckets`, `num_repeats`) and `Dataset.post_init` /
  `PipelineDataLoader` are unchanged; only the cache backend is swapped.
- **Tests**: `python -m pytest test/test_lazy_cache.py -q` (CPU-only, no CUDA,
  no DeepSpeed, no model downloads).
