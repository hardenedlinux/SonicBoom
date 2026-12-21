#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# community-multimodal-bench.sh — standalone community benchmark for SonicBoom
# multimodal workloads (image, video, TTS). Kept separate from
# tools/community-bench.sh (LLM text benchmarks) so contributors choose which
# modalities to run.

set -euo pipefail
export LC_ALL=C LANG=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BOOM_BIN="${REPO_ROOT}/build/bin/boom"
RUNS=1
OUT_FILE=""
VERBOSE_AUTOTUNE="${SONICBOOM_FATTN_REPORT:-0}"

IMAGE_MODEL=""
IMAGE_SIZE="1024x1024"
IMAGE_STEPS="8,12"
IMAGE_CACHE="off"

VIDEO_MODEL=""
VIDEO_LORA=""
VIDEO_LORA_HIGH=""
VIDEO_LORA_LOW=""
VIDEO_SIZE="480x832"
VIDEO_FRAMES=81
VIDEO_STEPS=4
VIDEO_CFG="1.0"
VIDEO_QUANT="q4_k"
VIDEO_720P=0

TTS_MODEL=""

usage() {
  cat <<'EOF'
Usage: tools/community-multimodal-bench.sh [options]

Standalone community benchmark for SonicBoom multimodal models (image, video,
TTS). Separate from tools/community-bench.sh (LLM benchmarks). Pass any
combination of --image-model, --video-model, and --tts-model.

Modality options:
  --image-model DIR       MOSS-Image model directory (T2I benchmark)
  --image-size WxH        image resolution (default 1024x1024)
  --image-steps LIST      comma-separated step counts (default 8,12)
  --image-cache MODE      off, balanced, or fast (default off)

  --video-model DIR       Wan2.2 model directory (TI2V-5B or T2V-A14B)
  --video-lora PATH       LoRA dir (auto-pairs high/low) or single .safetensors
  --video-lora-high FILE  high-noise LoRA .safetensors (with --video-lora-low)
  --video-lora-low FILE   low-noise LoRA .safetensors (with --video-lora-high)
  --video-size WxH        video resolution (default 480x832)
  --video-frames N        frame count, 1 mod 4 (default 81)
  --video-steps N         denoising steps (default 4)
  --video-cfg X           CFG scale (default 1.0)
  --video-quant Q         q4_k or q8_0 (default q4_k)
  --video-720p            also run a 704x1280 61f pass

  --tts-model DIR         CosyVoice3 model directory (plain + --instruct)

Common options:
  --boom PATH             boom binary (default build/bin/boom)
  --runs N                runs per case (default 1)
  --out FILE              log file (default sonicboom-multimodal-bench-<ts>.log)
  --verbose-autotune      keep autotune detail lines in the log
  -h, --help              show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-model)     IMAGE_MODEL="$2"; shift 2 ;;
    --image-size)      IMAGE_SIZE="$2"; shift 2 ;;
    --image-steps)     IMAGE_STEPS="$2"; shift 2 ;;
    --image-cache)     IMAGE_CACHE="$2"; shift 2 ;;
    --video-model)     VIDEO_MODEL="$2"; shift 2 ;;
    --video-lora)      VIDEO_LORA="$2"; shift 2 ;;
    --video-lora-high) VIDEO_LORA_HIGH="$2"; shift 2 ;;
    --video-lora-low)  VIDEO_LORA_LOW="$2"; shift 2 ;;
    --video-size)      VIDEO_SIZE="$2"; shift 2 ;;
    --video-frames)    VIDEO_FRAMES="$2"; shift 2 ;;
    --video-steps)     VIDEO_STEPS="$2"; shift 2 ;;
    --video-cfg)       VIDEO_CFG="$2"; shift 2 ;;
    --video-quant)     VIDEO_QUANT="$2"; shift 2 ;;
    --video-720p)      VIDEO_720P=1; shift ;;
    --tts-model)       TTS_MODEL="$2"; shift 2 ;;
    --boom)            BOOM_BIN="$2"; shift 2 ;;
    --runs)            RUNS="$2"; shift 2 ;;
    --out)             OUT_FILE="$2"; shift 2 ;;
    --verbose-autotune) VERBOSE_AUTOTUNE=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$IMAGE_MODEL" && -z "$VIDEO_MODEL" && -z "$TTS_MODEL" ]]; then
  echo "error: pass at least one of --image-model, --video-model, or --tts-model" >&2
  usage >&2
  exit 2
fi

if [[ ! -x "$BOOM_BIN" ]]; then
  echo "error: boom binary not executable: $BOOM_BIN" >&2
  exit 2
fi

TS="$(date +%Y%m%d-%H%M%S)"
if [[ -z "$OUT_FILE" ]]; then
  OUT_FILE="sonicboom-multimodal-bench-${TS}.log"
fi
AUTOTUNE_LOG="${TMPDIR:-/tmp}/sb-mm-autotune-$$.log"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sb-mm-bench-XXXXXX")"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

exec > >(tee "$OUT_FILE") 2>&1

SUMMARY_ROWS=()

median_val() {
  printf '%s\n' "$@" | sort -n | awk '
    { a[NR] = $1 }
    END {
      if (NR == 0) { print "n/a"; exit }
      if (NR % 2 == 1) print a[(NR + 1) / 2]
      else printf "%.2f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2
    }'
}

run_monitored() {
  local run_log="$1"
  local time_file="$2"
  local gpu_file="$3"
  shift 3

  : > "$gpu_file"
  local mon_pid=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    (
      while true; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true
        sleep 1
      done
    ) > "$gpu_file" &
    mon_pid=$!
  fi

  local rc=0
  if [[ -x /usr/bin/time ]]; then
    /usr/bin/time -v -o "$time_file" "$@" > "$run_log" 2>&1 || rc=$?
  else
    local t0 t1
    t0="$(date +%s.%N)"
    "$@" > "$run_log" 2>&1 || rc=$?
    t1="$(date +%s.%N)"
    awk -v a="$t0" -v b="$t1" 'BEGIN { printf "wall=%.2f\n", b - a }' > "$time_file"
  fi

  if [[ -n "$mon_pid" ]]; then
    kill "$mon_pid" 2>/dev/null || true
    wait "$mon_pid" 2>/dev/null || true
  fi

  if [[ "$VERBOSE_AUTOTUNE" == "1" ]]; then
    cat "$run_log"
  else
    grep -E '\[SonicBoom autotune|\[boom_fattn_full\] autotune' "$run_log" >> "$AUTOTUNE_LOG" || true
    grep -vE '\[SonicBoom autotune|\[boom_fattn_full\] autotune' "$run_log" || true
  fi
  return "$rc"
}

parse_wall_s() {
  local time_file="$1"
  local raw
  raw="$(grep -F 'Elapsed (wall clock) time' "$time_file" 2>/dev/null | sed 's/.*: //' || true)"
  if [[ -z "$raw" ]]; then
    grep -oE 'wall=[0-9.]+' "$time_file" 2>/dev/null | cut -d= -f2 || echo "n/a"
    return
  fi
  awk -v t="$raw" 'BEGIN {
    n = split(t, p, ":")
    if (n == 3) printf "%.2f\n", p[1]*3600 + p[2]*60 + p[3]
    else if (n == 2) printf "%.2f\n", p[1]*60 + p[2]
    else printf "%.2f\n", p[1]
  }'
}

parse_rss_mb() {
  local time_file="$1"
  awk -F: '/Maximum resident set size/ { gsub(/[^0-9]/, "", $2); printf "%.0f\n", $2 / 1024; found=1 } END { if (!found) print "n/a" }' "$time_file" 2>/dev/null
}

parse_peak_gpu_mib() {
  local gpu_file="$1"
  if [[ ! -s "$gpu_file" ]]; then
    echo "n/a"
    return
  fi
  awk '/^[0-9]+$/ { if ($1 > m) m = $1 } END { if (m > 0) print m; else print "n/a" }' "$gpu_file"
}

echo "==== SonicBoom Multimodal Community Benchmark ===="
echo "date: $(date -Iseconds)"
echo "command: $0 (runs=$RUNS boom=$BOOM_BIN)"
echo "git_commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "uname: $(uname -srm)"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E 'Model name|^CPU\(s\):' || true
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || true
fi
echo ""

# ---- Image (MOSS-Image) ----
if [[ -n "$IMAGE_MODEL" ]]; then
  echo "== Image benchmark (MOSS-Image: $IMAGE_MODEL)"
  IMG_PROMPT="Photorealistic luxury editorial portrait of a graceful young woman in an ivory silk gown standing beside a sunlit garden veranda at golden hour, delicate natural skin texture, warm amber key light, shallow depth of field, 85mm prime lens, subtle film grain, masterpiece"
  IFS=',' read -r -a STEP_LIST <<< "$IMAGE_STEPS"
  for steps in "${STEP_LIST[@]}"; do
    walls=()
    rss_max="n/a"
    gpu_max="n/a"
    for ((r = 1; r <= RUNS; r++)); do
      echo "-- image ${IMAGE_SIZE} steps=${steps} cache=${IMAGE_CACHE} run ${r}/${RUNS}"
      rlog="${WORK_DIR}/img_${steps}_${r}.log"
      tfile="${WORK_DIR}/img_${steps}_${r}.time"
      gfile="${WORK_DIR}/img_${steps}_${r}.gpu"
      out_png="${WORK_DIR}/img_${steps}_${r}.png"
      run_monitored "$rlog" "$tfile" "$gfile" \
        "$BOOM_BIN" image --model "$IMAGE_MODEL" --prompt "$IMG_PROMPT" \
        --size "$IMAGE_SIZE" --steps "$steps" --step-cache "$IMAGE_CACHE" \
        --seed 42 --out "$out_png"
      w="$(parse_wall_s "$tfile")"
      rss_max="$(parse_rss_mb "$tfile")"
      gpu_max="$(parse_peak_gpu_mib "$gfile")"
      walls+=("$w")
    done
    med="$(median_val "${walls[@]}")"
    SUMMARY_ROWS+=("| Image | MOSS-Image ${IMAGE_SIZE}, ${steps} steps, cache=${IMAGE_CACHE} | ${med} s | ${gpu_max} MiB | ${rss_max} MiB |")
  done
  echo ""
fi

# ---- Video (Wan2.2) ----
run_video_case() {
  local label="$1"
  local vsize="$2"
  local vframes="$3"
  local vprompt="Photorealistic luxury cinema close-up portrait of a graceful young woman in an ivory silk dress on a sunlit terrace at golden hour, gentle breeze lifting strands of glossy dark hair, serene expressive eyes, sharp natural skin texture, warm amber key light, shallow depth of field, 85mm lens, subtle film grain, masterpiece"
  local walls=()
  local rss_max="n/a"
  local gpu_max="n/a"
  local lora_args=()
  if [[ -n "$VIDEO_LORA_HIGH" && -n "$VIDEO_LORA_LOW" ]]; then
    lora_args=(--lora-high "$VIDEO_LORA_HIGH" --lora-low "$VIDEO_LORA_LOW")
  elif [[ -n "$VIDEO_LORA" ]]; then
    lora_args=(--lora "$VIDEO_LORA")
  fi

  for ((r = 1; r <= RUNS; r++)); do
    echo "-- video ${label} (${vsize}, ${vframes}f, steps=${VIDEO_STEPS}, cfg=${VIDEO_CFG}, quant=${VIDEO_QUANT}) run ${r}/${RUNS}"
    rlog="${WORK_DIR}/vid_${label}_${r}.log"
    tfile="${WORK_DIR}/vid_${label}_${r}.time"
    gfile="${WORK_DIR}/vid_${label}_${r}.gpu"
    out_mp4="${WORK_DIR}/vid_${label}_${r}.mp4"
    run_monitored "$rlog" "$tfile" "$gfile" \
      "$BOOM_BIN" video --model "$VIDEO_MODEL" "${lora_args[@]}" \
      --prompt "$vprompt" --size "$vsize" --frames "$vframes" \
      --steps "$VIDEO_STEPS" --cfg "$VIDEO_CFG" --quant "$VIDEO_QUANT" \
      --step-cache off --seed 42 --out "$out_mp4"
    w="$(parse_wall_s "$tfile")"
    rss_max="$(parse_rss_mb "$tfile")"
    gpu_max="$(parse_peak_gpu_mib "$gfile")"
    walls+=("$w")
  done
  local med
  med="$(median_val "${walls[@]}")"
  SUMMARY_ROWS+=("| Video | Wan2.2 ${vsize}, ${vframes}f, ${VIDEO_STEPS} steps, cfg=${VIDEO_CFG}, ${VIDEO_QUANT} | ${med} s | ${gpu_max} MiB | ${rss_max} MiB |")
}

if [[ -n "$VIDEO_MODEL" ]]; then
  echo "== Video benchmark (Wan2.2: $VIDEO_MODEL)"
  run_video_case "main" "$VIDEO_SIZE" "$VIDEO_FRAMES"
  if [[ "$VIDEO_720P" == "1" ]]; then
    run_video_case "720p" "704x1280" 61
  fi
  echo ""
fi

# ---- TTS (CosyVoice3) ----
if [[ -n "$TTS_MODEL" ]]; then
  echo "== TTS benchmark (CosyVoice3: $TTS_MODEL)"
  TTS_TEXT="Welcome to SonicBoom. Zero Python, zero PyTorch, pure native inference."
  for mode in plain instruct; do
    walls=()
    rss_max="n/a"
    gpu_max="n/a"
    rtf="n/a"
    for ((r = 1; r <= RUNS; r++)); do
      echo "-- tts ${mode} run ${r}/${RUNS}"
      rlog="${WORK_DIR}/tts_${mode}_${r}.log"
      tfile="${WORK_DIR}/tts_${mode}_${r}.time"
      gfile="${WORK_DIR}/tts_${mode}_${r}.gpu"
      out_wav="${WORK_DIR}/tts_${mode}_${r}.wav"
      extra=()
      if [[ "$mode" == "instruct" ]]; then
        extra=(--instruct "Please speak slowly and calmly.")
      fi
      run_monitored "$rlog" "$tfile" "$gfile" \
        "$BOOM_BIN" tts --model "$TTS_MODEL" --text "$TTS_TEXT" "${extra[@]}" \
        --seed 42 --out "$out_wav"
      w="$(parse_wall_s "$tfile")"
      rss_max="$(parse_rss_mb "$tfile")"
      gpu_max="$(parse_peak_gpu_mib "$gfile")"
      walls+=("$w")
      if command -v ffprobe >/dev/null 2>&1 && [[ -f "$out_wav" ]]; then
        dur="$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$out_wav" 2>/dev/null || echo "")"
        if [[ -n "$dur" && "$w" != "n/a" ]]; then
          rtf="$(awk -v w="$w" -v d="$dur" 'BEGIN { if (d > 0) printf "%.2f (dur %.2fs)", w / d, d; else print "n/a" }')"
        fi
      fi
    done
    med="$(median_val "${walls[@]}")"
    SUMMARY_ROWS+=("| TTS | CosyVoice3 (${mode}, RTF ${rtf}) | ${med} s | ${gpu_max} MiB | ${rss_max} MiB |")
  done
  echo ""
fi

echo "==== Multimodal Benchmark Summary ===="
echo "median of ${RUNS} run(s); paste this table into your GitHub benchmark issue"
echo ""
echo "| Modality | Case | Wall | Peak GPU | Max RSS |"
echo "|---|---|---:|---:|---:|"
for row in "${SUMMARY_ROWS[@]}"; do
  echo "$row"
done
echo ""
echo "log written to: ${OUT_FILE}"
if [[ "$VERBOSE_AUTOTUNE" != "1" && -s "$AUTOTUNE_LOG" ]]; then
  echo "autotune details: ${AUTOTUNE_LOG}"
fi
