#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
GUI_ENV="${GUI_ENV:-csros_2}"
SAM2S_ENV="${SAM2S_ENV:-csros_sam2s_py310}"
export SAM2S_PORT="${SAM2S_PORT:-17345}"

usage() {
  cat <<'EOF'
Usage: ./run_vppv_stack.sh [--gui-only]

Launch the desktop GUI and a local SAM2S server. Install model assets in ./models
or set SURGICALCOPILOT_MODEL_DIR to an absolute path.
Use --gui-only to open the GUI without starting a SAM2S server.
EOF
}

gui_only=false
case "${1:-}" in
  "") ;;
  --gui-only) gui_only=true ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  usage >&2
  exit 2
fi

export SURGICALCOPILOT_MODEL_DIR="${SURGICALCOPILOT_MODEL_DIR:-$ROOT/models}"
if [[ "$SURGICALCOPILOT_MODEL_DIR" != /* ]]; then
  SURGICALCOPILOT_MODEL_DIR="$PWD/$SURGICALCOPILOT_MODEL_DIR"
fi

if ! "$gui_only"; then
  sam2s_dir="$ROOT/vppv_voice/Visual_Parsing/SAM2S_inference/SAM2S_inference"
  sam2s_server="$sam2s_dir/agent/sam2s_socket_server.py"
  sam2s_cfg="$sam2s_dir/sam2/configs/sam2.1/sam2.1_hiera_b+_512.yaml"
  sam2s_ckpt="$SURGICALCOPILOT_MODEL_DIR/sam2s/checkpoint_sam2s.pt"
  export SAM2S_CLIP_DIR="${SAM2S_CLIP_DIR:-$SURGICALCOPILOT_MODEL_DIR/sam2s/clip-vit-base-patch32}"
  for required_path in "$sam2s_server" "$sam2s_cfg" "$sam2s_ckpt" "$SAM2S_CLIP_DIR/config.json"; do
    if [[ ! -f "$required_path" ]]; then
      printf 'Missing SAM2S file: %s\n' "$required_path" >&2
      exit 1
    fi
  done
  export SAM2S_HOST=127.0.0.1
fi

conda_exe="${CONDA_EXE:-$(command -v conda || true)}"
conda_exe="${conda_exe:-$HOME/miniconda3/bin/conda}"
conda_sh="${conda_exe%/bin/conda}/etc/profile.d/conda.sh"
if [[ ! -f "$conda_sh" ]]; then
  printf 'Could not find conda.sh. Set CONDA_EXE to the conda executable.\n' >&2
  exit 1
fi
source "$conda_sh"

python3 "$ROOT/tools/stop_vppv_stack.py" --root "$ROOT"
pids=()
cleanup() {
  if (( ${#pids[@]} )); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! "$gui_only"; then
  (
    # Checkout-specific cwd lets the restart helper identify ownership.
    cd "$ROOT"
    conda activate "$SAM2S_ENV"
    exec python "$sam2s_server" --host "$SAM2S_HOST" --port "$SAM2S_PORT" \
      --device cuda:0 --sam2-cfg "$sam2s_cfg" --sam2-ckpt "$sam2s_ckpt"
  ) &
  pids+=("$!")
fi
(
  cd "$ROOT/GUI_QT_English"
  conda activate "$GUI_ENV"
  exec python "$ROOT/GUI_QT_English/run.py"
) &
pids+=("$!")
wait -n "${pids[@]}"
