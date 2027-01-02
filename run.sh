#!/usr/bin/env bash
# ==============================================================================
# hzr12/diffusion-pipe — Anima 全参 + Form-B 惰性 LRU + booru_live 流式数据
#                       + ModelScope 自动上传，一键运行脚本 (Linux/ROCm)
#
# 目标机器: 1x AMD Radeon PRO W7900D 48GB (ROCm), 55GB RAM, 25GB/100GB workspace
# 启动（只需填 3 个变量）:
#   export ANIMA_MODEL=/path/to/你的主权重.safetensors      # 自己选的 Anima 权重
#   export MODELSCOPE_TOKEN=ms-xxxx                        # 上传用
#   export MODELSCOPE_REPO=your-name/anima-fft            # 上传目标仓库
#   ./run.sh                  # 全量训练（自动从 ModelScope 检查/恢复最新检查点 + VAE/Qwen3 + 流式数据）
#   ./run.sh --steps 50        # 冒烟 50 步（不自动 resume；除非同时 --resume）
#   ./run.sh --resume          # 强制从 ModelScope latest.json 拉最新检查点并续训（失败则报错退出）
#   ./run.sh --fresh           # 忽略远端检查点，从零开始
#   ./run.sh --probe           # 只体检环境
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

ANIMA_MODEL="${ANIMA_MODEL:-}"           # 必填：你自己的 Anima 主权重 .safetensors 路径
MS_ANIMA_REPO="${MS_ANIMA_REPO:-circlestone-labs/Anima}"
MS_VAE_FILE="${MS_VAE_FILE:-split_files/vae/qwen_image_vae.safetensors}"
MS_LLM_FILE="${MS_LLM_FILE:-split_files/text_encoders/qwen_3_06b_base.safetensors}"
VAE_PATH="$MODEL_DIR/qwen_image_vae.safetensors"
LLM_PATH="$MODEL_DIR/qwen_3_06b_base.safetensors"

HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
DATA_SOURCE="${DATA_SOURCE:-hf}"          # hf | modelscope (仅 danbooru2026)
BOORU_SOURCES="${BOORU_SOURCES:-danbooru2026,gelbooru2026}"
BOORU_SFW="${BOORU_SFW:-3000000}"         # 首期 5.5M：SFW 3.0M
BOORU_NSFW="${BOORU_NSFW:-2500000}"       #             NSFW 2.5M
NL_RATIO="${NL_RATIO:-0.35}"              # 严格样本级 35% 自然语言(essence-2026)
NL_E621_RATIO="${NL_E621_RATIO:-0.15}"    # NL 内 15% e621
INCLUDE_ESSENCE="${INCLUDE_ESSENCE:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-5500000}"
RESOLUTIONS="${RESOLUTIONS:-512}"
LRU_GB="${LRU_GB:-5.0}"
WARMUP_SAMPLES="${WARMUP_SAMPLES:-128}"
UPLOAD_INTERVAL="${UPLOAD_INTERVAL:-20}"
KEEP_LOCAL_CHECKPOINTS="${KEEP_LOCAL_CHECKPOINTS:-2}"   # 本地只保留最新 N 份 global_step*（上传成功后清理）
PREFETCH_SAMPLES="${PREFETCH_SAMPLES:-16}"             # 异步预取：每个 AR 桶提前下载/预处理多少张
PREFETCH_WORKERS="${PREFETCH_WORKERS:-2}"              # 异步预取：全局并发下载线程数
AUTO_RESUME="${AUTO_RESUME:-1}"                       # 1 = 启动时自动从 ModelScope latest.json 续训
CHECKPOINT_MINUTES="${CHECKPOINT_MINUTES:-20}"
SAVE_EVERY_EPOCHS="${SAVE_EVERY_EPOCHS:-1}"
EPOCHS="${EPOCHS:-1000}"
LR="${LR:-1e-5}"

log() { printf '\033[1;36m[run]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[run] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

DO_PROBE=0
DO_RESUME=0
DO_FRESH=0
STEPS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --probe)          DO_PROBE=1; shift ;;
    --resume)          DO_RESUME=1; shift ;;
    --fresh)          DO_FRESH=1; shift ;;
    --steps)           STEPS="$2"; shift 2 ;;
    -h|--help)         sed -n '2,19p' "$0"; exit 0 ;;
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

# ------------------------------------------------------------------------------
# 0.5 本次运行日志：无论成功/失败/异常退出（含 Ctrl+C、SIGTERM），退出后都上传到 ModelScope
#     由 auto_upload.run_log 监督整次运行：tee 到 logs/run_<时间戳>.log，
#     退出时把完整日志上传到 <MODELSCOPE_REPO>:logs/<文件名>（失败不影响退出码）。
# ------------------------------------------------------------------------------
if [[ "${DIFFUSION_PIPE_RUN_LOG_WRAPPED:-0}" != "1" ]]; then
  RUN_LOG="${RUN_LOG:-$ROOT_DIR/logs/run_$(date +%Y%m%d_%H%M%S)_$$.log}"
  export DIFFUSION_PIPE_RUN_LOG_WRAPPED=1
  export RUN_LOG
  if python -c "import tomllib" >/dev/null 2>&1; then
    exec python -u -m auto_upload.run_log --log "$RUN_LOG" --config "$CONFIG_MAIN" -- bash "$0" "$@"
  else
    log "WARN: python/tomllib 不可用，跳过 run_log 监督与退出上传（仍写 $LOG_FILE）"
  fi
fi
RUN_LOG="${RUN_LOG:-$ROOT_DIR/logs/run_$(date +%Y%m%d_%H%M%S).log}"
log "run log     : $RUN_LOG (uploaded to ModelScope on exit)"

mkdir -p "$MODEL_DIR" "$OUTPUT_DIR" "$CACHE_DIR" "$ROOT_DIR/configs" "$ROOT_DIR/logs"

# ------------------------------------------------------------------------------
# 1. 环境自检
# ------------------------------------------------------------------------------
log "Python: $(python -V 2>&1)"

# diffusion-pipe 需要全部 submodules：utils/patches.py 在 import 时就会
# `import hyvideo`（submodules/HunyuanVideo），ComfyUI 也是 import 时必须的；
# 其余模型子模块用于各自模型（lazy import）。云机 git clone 如果没带
# --recurse-submodules 会在这里缺目录，所以统一初始化/校验全部子模块，
# 自动尝试多个 GitHub 镜像。
if [[ -f "$ROOT_DIR/scripts/init_submodules.sh" ]]; then
  log "初始化/校验全部 submodules（多 GitHub 镜像自动切换）..."
  bash "$ROOT_DIR/scripts/init_submodules.sh" \
    || die "无法拉取全部 submodules；可设置 GITHUB_MIRRORS 后重试 scripts/init_submodules.sh"
else
  log "初始化/校验全部 submodules（git 默认源）..."
  git submodule update --init --depth 1 \
    || die "无法拉取全部 submodules；请手动执行: git submodule update --init --depth 1"
fi
# 逐个确认所有 gitlink 子模块都已检出（非空），避免训练到一半才发现缺模块。
while read -r _mode _sha subpath; do
  [[ -e "$ROOT_DIR/$subpath/.git" ]] \
    || die "submodule 未初始化: $subpath（请运行 bash scripts/init_submodules.sh）"
done < <(git ls-files --stage | awk '$1 == "160000" {print $1, $2, $4}')
[[ -d "$ROOT_DIR/submodules/ComfyUI/comfy_api" ]] \
  || die "submodules/ComfyUI/comfy_api 不存在，请检查 submodule 是否完整"

python - <<'PY' || die "ROCm PyTorch / bf16 不可用（请用 Linux + ROCm 版 torch，不要用 Windows 的 cpu 版）"
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() == False"
name = torch.cuda.get_device_name(0)
assert torch.cuda.is_bf16_supported(), "bf16 not supported"
print(f"[run] GPU: {name} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB | bf16: OK")
PY

python -c "import deepspeed, datasets, pyarrow, requests, PIL, safetensors, toml, tqdm" \
  || die "缺少依赖，先执行: pip install deepspeed datasets pyarrow requests pillow safetensors toml tqdm modelscope"

# ------------------------------------------------------------------------------
# 2. 权重：主模型自己给；VAE + Qwen3 CLIP 从 ModelScope 官方仓库下载
# ------------------------------------------------------------------------------
if [[ "$DO_PROBE" == "1" ]]; then
  log "probe OK"; exit 0
fi
[[ -n "$ANIMA_MODEL" && -s "$ANIMA_MODEL" ]] || die "请先 export ANIMA_MODEL=/path/to/你的Anima主权重.safetensors"

ms_download() {
  local src="$1" dst="$2"
  local url="https://modelscope.cn/models/$MS_ANIMA_REPO/resolve/master/$src"
  if [[ -s "$dst" ]]; then log "exists: $dst"; return 0; fi
  log "ModelScope 下载 $src"
  curl --http1.1 -C - --retry 5 --retry-delay 3 -fL -o "$dst.part" "$url" \
    || die "下载失败: $url （可安装 modelscope CLI: modelscope download --model $MS_ANIMA_REPO $src --local_dir $MODEL_DIR）"
  mv "$dst.part" "$dst"
}
ms_download "$MS_VAE_FILE" "$VAE_PATH"
ms_download "$MS_LLM_FILE" "$LLM_PATH"

# ------------------------------------------------------------------------------
# 3. 生成主训练 TOML（Anima 全参 / LoRA，ROCm 启动参数，自动上传）
# ------------------------------------------------------------------------------
log "mode = Full Fine-Tune (FFT, no [adapter])"

# max_steps is a top-level TOML key: it MUST be written before the first
# [table] header (previously appended after [auto_upload], where it became
# auto_upload.max_steps and --steps silently did nothing).
MAX_STEPS_LINE=""
if [[ -n "$STEPS" ]]; then
  [[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || die "--steps 需要正整数，得到: $STEPS"
  MAX_STEPS_LINE="max_steps = $STEPS"
fi

cat > "$CONFIG_MAIN" <<EOF
# Auto-generated by run.sh -- Anima on ROCm (W7900D 48GB)
output_dir = '$OUTPUT_DIR'
dataset = '$CONFIG_DATA'

epochs = $EPOCHS
$MAX_STEPS_LINE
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
transformer_path = '$ANIMA_MODEL'
vae_path = '$VAE_PATH'
llm_path = '$LLM_PATH'
dtype = 'bfloat16'
llm_adapter_lr = 0

[optimizer]
type = 'adamw_optimi'
lr = $LR
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-8

[auto_upload]
repo_id = '${MODELSCOPE_REPO:-}'
# token 只从环境变量 MODELSCOPE_TOKEN 读取，不写入文件（避免被上传/误提交）
upload_interval_minutes = $UPLOAD_INTERVAL
private = true
max_workers = 4
keep_local_checkpoints = $KEEP_LOCAL_CHECKPOINTS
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
# 异步获取+CPU 预处理：后台线程提前下载 future samples，训练线程只做 GPU VAE/TE encode
prefetch_samples = $PREFETCH_SAMPLES
prefetch_workers = $PREFETCH_WORKERS

[source]
plugin = 'booru_live'
sources = $SOURCES_TOML
data_source = '$DATA_SOURCE'
buckets = {sfw = $BOORU_SFW, nsfw = $BOORU_NSFW}
include_essence = $INCLUDE_ESSENCE
nl_ratio = $NL_RATIO
nl_e621_ratio = $NL_E621_RATIO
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
# 自动续训：默认启动即检查 ModelScope latest.json 并恢复最新检查点；
# --fresh 关闭，--resume 强制（失败会退出），--steps 冒烟默认不恢复。
WANT_AUTO_RESUME=0
if [[ "$DO_FRESH" == "1" ]]; then
  log "--fresh：忽略远端检查点，从零开始"
elif [[ "$DO_RESUME" == "1" ]]; then
  WANT_AUTO_RESUME=1
elif [[ "$AUTO_RESUME" == "1" && -z "$STEPS" ]]; then
  WANT_AUTO_RESUME=1
fi
if [[ "$WANT_AUTO_RESUME" == "1" ]]; then
  if [[ -z "${MODELSCOPE_REPO:-}" ]]; then
    if [[ "$DO_RESUME" == "1" ]]; then
      die "--resume 需要 MODELSCOPE_REPO"
    fi
    log "未设置 MODELSCOPE_REPO，跳过自动续训检查"
  else
    log "自动续训：从 ModelScope ($MODELSCOPE_REPO) 检查最新 checkpoint ..."
    set +e
    # resume.py writes all diagnostics to stderr; stdout carries only the run name.
    MS_RUN_NAME="$(MODELSCOPE_REPO="$MODELSCOPE_REPO" OUTPUT_DIR="$OUTPUT_DIR" \
      python -m auto_upload.resume)"
    MS_RC=$?
    set -e
    MS_RUN_NAME="${MS_RUN_NAME//$'\r'/}"
    MS_RUN_NAME="$(printf '%s' "$MS_RUN_NAME" | tail -n 1 | tr -d '[:space:]')"
    if [[ "$MS_RC" -ne 0 ]]; then
      if [[ "$DO_RESUME" == "1" ]]; then
        die "从 ModelScope 恢复 checkpoint 失败（exit $MS_RC）"
      fi
      log "WARN: 自动续训检查失败（exit $MS_RC），从零开始"
      MS_RUN_NAME=""
    fi
    if [[ -n "$MS_RUN_NAME" ]]; then
      RESUME_ARGS+=(--resume_from_checkpoint "$MS_RUN_NAME")
      log "自动续训：恢复 run=$MS_RUN_NAME"
    else
      log "ModelScope 无可用 checkpoint，从零开始"
    fi
  fi
fi
FINAL_CFG="$CONFIG_MAIN"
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
