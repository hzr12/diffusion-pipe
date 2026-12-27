#!/usr/bin/env bash
# ==============================================================================
# hzr12/diffusion-pipe — Anima 全参 + Form-B 惰性 LRU + booru_live 流式数据
#                       + ModelScope 自动上传，一键运行脚本 (Linux/ROCm)
#
# 目标机器: 1x AMD Radeon PRO W7900D 48GB (ROCm), 55GB RAM, 25GB/100GB workspace
# 启动:
#   export MODELSCOPE_TOKEN=ms-xxxx
#   export MODELSCOPE_REPO=your-name/anima-fft
#   ./run.sh                  # 全量训练（首次自动下载 Anima 权重 + 生成配置）
#   ./run.sh --probe           # 只检查环境/依赖/GPU，不训练
#   ./run.sh --download-models # 只下载 3 个 Anima 权重文件
#   ./run.sh --resume          # 从 output_dir 最新 run 恢复
#   ./run.sh --steps 50        # 冒烟：只跑 50 步
#   ./run.sh --lora           # 改跑 LoRA（默认全参 FFT）
# ==============================================================================
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# ------------------------------------------------------------------------------
# 0. 可覆盖的路径与参数
# ------------------------------------------------------------------------------
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/models/Anima}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/output}"
CACHE_DIR="${CACHE_DIR:-$ROOT_DIR/cache}"
CONFIG_MAIN="${CONFIG_MAIN:-$ROOT_DIR/configs/anima_fft.toml}"
CONFIG_DATA="${CONFIG_DATA:-$ROOT_DIR/configs/anima_booru.toml}"
LOG_FILE="${LOG_FILE:-$ROOT_DIR/train.log}"

ANIMA_REPO="${ANIMA_REPO:-circlestone-labs/Anima}"
TRANSFORMER_FILE="${TRANSFORMER_FILE:-anima-base-v1.0.safetensors}"
ANIMA_SOURCE_PATH="${ANIMA_SOURCE_PATH:-split_files/diffusion_models/$TRANSFORMER_FILE}"
VAE_SOURCE_PATH="${VAE_SOURCE_PATH:-split_files/vae/qwen_image_vae.safetensors}"
LLM_SOURCE_PATH="${LLM_SOURCE_PATH:-split_files/text_encoders/qwen_3_06b_base.safetensors}"

HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
DATA_SOURCE="${DATA_SOURCE:-hf}"          # hf | modelscope (仅 danbooru2026)
BOORU_SOURCES="${BOORU_SOURCES:-danbooru2026,gelbooru2026}"
BOORU_BUCKETS_SFW="${BOORU_BUCKETS_SFW:-50000}"
BOORU_BUCKETS_NSFW="${BOORU_BUCKETS_NSFW:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-100000}"
RESOLUTIONS="${RESOLUTIONS:-512}"

LRU_GB="${LRU_GB:-5.0}"
WARMUP_SAMPLES="${WARMUP_SAMPLES:-128}"
UPLOAD_INTERVAL="${UPLOAD_INTERVAL:-20}"
CHECKPOINT_MINUTES="${CHECKPOINT_MINUTES:-20}"
SAVE_EVERY_EPOCHS="${SAVE_EVERY_EPOCHS:-1}"
EPOCHS="${EPOCHS:-1000}"
LR="${LR:-1e-5}"

log() { printf '\033[1;36m[run]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[run] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

DO_PROBE=0
DO_DOWNLOAD=0
DO_RESUME=0
USE_LORA=0
STEPS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --probe)          DO_PROBE=1; shift ;;
    --download-models) DO_DOWNLOAD=1; shift ;;
    --resume)          DO_RESUME=1; shift ;;
    --lora)           USE_LORA=1; shift ;;
    --steps)           STEPS="$2"; shift 2 ;;
    -h|--help)         sed -n '2,18p' "$0"; exit 0 ;;
    *)                 die "unknown argument: $1 (use --help)" ;;
  esac
done

export HF_ENDPOINT DATA_SOURCE
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-0}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE="${FLASH_ATTENTION_TRITON_AMD_ENABLE:-TRUE}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# graceful stop: touch $OUTPUT_DIR/save_quit (auto-upload drains on exit)

mkdir -p "$MODEL_DIR" "$OUTPUT_DIR" "$CACHE_DIR" "$ROOT_DIR/configs"

# ------------------------------------------------------------------------------
# 1. 环境自检
# ------------------------------------------------------------------------------
log "Python: $(python -V 2>&1)"
python - <<'PY' || die "ROCm PyTorch / bf16 不可用（请用 Linux + ROCm 版 torch，不要用 Windows 的 cpu 版）"
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() == False"
name = torch.cuda.get_device_name(0)
assert torch.cuda.is_bf16_supported(), "bf16 not supported"
print(f"[run] GPU: {name} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB | bf16: OK")
PY

python -c "import deepspeed, datasets, pyarrow, requests, PIL, safetensors, toml, tqdm" \
  || die "缺少依赖，先执行: pip install deepspeed datasets pyarrow requests pillow safetensors toml tqdm modelscope"

if [[ "$DO_PROBE" == "1" ]]; then
  log "probe OK"; exit 0
fi

# ------------------------------------------------------------------------------
# 2. 下载 Anima 官方 ComfyUI 权重（断点续传，可重入）
# ------------------------------------------------------------------------------
download_one() {
  local src="$1" dst="$2"
  local url="$HF_ENDPOINT/$ANIMA_REPO/resolve/main/$src"
  if [[ -s "$dst" ]]; then
    log "exists: $dst ($(du -h "$dst" | cut -f1))"
    return 0
  fi
  log "downloading $src -> $dst"
  curl --http1.1 -C - --retry 5 --retry-delay 3 -fL -o "$dst.part" "$url" \
    || die "download failed: $url  (可在浏览器手动下载到 $dst)"
  mv "$dst.part" "$dst"
}

download_models() {
  download_one "$ANIMA_SOURCE_PATH" "$MODEL_DIR/$TRANSFORMER_FILE"
  download_one "$VAE_SOURCE_PATH"   "$MODEL_DIR/qwen_image_vae.safetensors"
  download_one "$LLM_SOURCE_PATH"   "$MODEL_DIR/qwen_3_06b_base.safetensors"
}

if [[ "$DO_DOWNLOAD" == "1" ]]; then
  download_models; log "models ready"; exit 0
fi
download_models

# ------------------------------------------------------------------------------
# 3. 生成主训练 TOML（Anima 全参 / LoRA，ROCm 启动参数，自动上传）
# ------------------------------------------------------------------------------
ADAPTER_BLOCK=""
if [[ "$USE_LORA" == "1" ]]; then
  ADAPTER_BLOCK="
[adapter]
type = 'lora'
rank = 32
dtype = 'bfloat16'"
  log "mode = LoRA rank32"
else
  log "mode = Full Fine-Tune (FFT, no [adapter])"
fi

cat > "$CONFIG_MAIN" <<EOF
# Auto-generated by run.sh -- Anima on ROCm (W7900D 48GB)
output_dir = '$OUTPUT_DIR'
dataset = '$CONFIG_DATA'

epochs = $EPOCHS
micro_batch_size_per_gpu = 1
pipeline_stages = 1
gradient_accumulation_steps = 4
gradient_clipping = 1.0
warmup_steps = 100

eval_every_n_epochs = 0
eval_before_first_step = false
eval_micro_batch_size_per_gpu = 1
eval_gradient_accumulation_steps = 1

save_every_n_epochs = $SAVE_EVERY_EPOCHS
checkpoint_every_n_minutes = $CHECKPOINT_MINUTES
eval_every_n_steps = 0
eval_every_n_examples = 0
activation_checkpointing = true
partition_method = 'parameters'
save_dtype = 'bfloat16'
caching_batch_size = 1
steps_per_print = 1
logging_steps = 10
x_axis_examples = false

[model]
type = 'anima'
transformer_path = '$MODEL_DIR/$TRANSFORMER_FILE'
vae_path = '$MODEL_DIR/qwen_image_vae.safetensors'
llm_path = '$MODEL_DIR/qwen_3_06b_base.safetensors'
dtype = 'bfloat16'
llm_adapter_lr = 0

$ADAPTER_BLOCK

[optimizer]
type = 'adamw_optimi'
lr = $LR
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-8

[auto_upload]
repo_id = '${MODELSCOPE_REPO:-}'
token = '${MODELSCOPE_TOKEN:-}'
upload_interval_minutes = $UPLOAD_INTERVAL
private = true
max_workers = 4
EOF

# ------------------------------------------------------------------------------
# 4. 生成 booru_live 流式 + Form-B 惰性 LRU 数据集 TOML
# ------------------------------------------------------------------------------
SOURCES_TOML=""
IFS=',' read -r -a _src <<< "$BOORU_SOURCES"
for s in "${_src[@]}"; do SOURCES_TOML="'$s', $SOURCES_TOML"; done
SOURCES_TOML="[${SOURCES_TOML%, }]"

cat > "$CONFIG_DATA" <<EOF
# Auto-generated by run.sh -- booru_live streaming + bounded lazy LRU
[lazy_cache]
enabled = true
max_size_gb = $LRU_GB
warmup_samples = $WARMUP_SAMPLES
eviction_batch = 16
cache_dir = '$CACHE_DIR'

[source]
plugin = 'booru_live'
sources = $SOURCES_TOML
data_source = '$DATA_SOURCE'
buckets = {sfw = $BOORU_BUCKETS_SFW, nsfw = $BOORU_BUCKETS_NSFW}
max_samples = $MAX_SAMPLES
max_side = $RESOLUTIONS
seed = 42
caption_prefix = ''

resolutions = [$RESOLUTIONS]
enable_ar_bucket = true
min_ar = 0.5
max_ar = 2.0
num_ar_buckets = 7
frame_buckets = [1]

[[directory]]
path = '$CACHE_DIR/placeholder'
num_repeats = 1
EOF

# ------------------------------------------------------------------------------
# 5. 启动训练
# ------------------------------------------------------------------------------
RESUME_ARGS=()
if [[ "$DO_RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume_from_checkpoint)
fi
STEPS_ARGS=()
if [[ -n "$STEPS" ]]; then
  # 通过覆盖 max_steps 需要临时配置；这里用 sed 生成一份带 max_steps 的临时文件
  TMP_CFG="$ROOT_DIR/configs/anima_fft_steps.toml"
  cp "$CONFIG_MAIN" "$TMP_CFG"
  echo "" >> "$TMP_CFG"
  echo "max_steps = $STEPS" >> "$TMP_CFG"
  FINAL_CFG="$TMP_CFG"
else
  FINAL_CFG="$CONFIG_MAIN"
fi
[[ -f "$FINAL_CFG" ]] || die "config missing: $FINAL_CFG"

log "main config : $CONFIG_MAIN"
log "data config : $CONFIG_DATA"
log "output dir  : $OUTPUT_DIR"
log "log file    : $LOG_FILE"
log "launching deepspeed (ROCm) ..."

# 不用 pipe 到 tail（会缓冲 stdout）：直接重定向到文件，另开终端 tail -F
deepspeed --num_gpus=1 train.py --deepspeed --lazy_cache \
  --i_know_what_i_am_doing "${RESUME_ARGS[@]}" \
  --config "$FINAL_CFG" 2>&1 | tee "$LOG_FILE"

log "TRAINING FINISHED (uploads drained on exit)"
