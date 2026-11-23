#!/usr/bin/env bash
# =============================================================================
# run_quant.sh -- Chapter 3 Vitis AI PTQ quantization, compilation & host check
# Usage: bash quant/run_quant.sh calib|test|compile|host|all [options]
# =============================================================================
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash quant/run_quant.sh <calib|test|compile|host|all> [options]

Options:
  --dataset DIR   Dataset root containing LOD_test/ and PASCAL_test/ (default: $AI_DATASET or <repo>/dataset)
  --work DIR      Working output directory (default: $AI_WORK or <repo>/work)
  --wheels DIR    Directory containing ultralytics==8.3.0 wheel (default: <work>/wheels_quant)
  --model FILE    Input .pt checkpoint path (default: <repo>/models/yolov8n/yolov8n.pt)
  --tag NAME      Output tag / xmodel name prefix (default: yolov8n_dpu_ch3)
  -h, --help      Show this help message
EOF
}

if [[ $# -lt 1 ]]; then usage >&2; exit 2; fi
case "$1" in
  -h|--help) usage; exit 0 ;;
  calib|test|compile|host|all) STAGE="$1"; shift ;;
  *) echo "Unknown stage: $1" >&2; usage >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
DATASET_DIR="${AI_DATASET:-$REPO_DIR/dataset}"
WORK_DIR="${AI_WORK:-$REPO_DIR/work}"
WHEELS_DIR="${AI_QUANT_WHEELS:-}"
MODEL_PATH="$REPO_DIR/models/yolov8n/yolov8n.pt"
TAG="yolov8n_dpu_ch3"
IMAGE="${VITIS_AI_IMAGE:-xilinx/vitis-ai-pytorch-cpu:latest}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET_DIR="$2"; shift 2 ;;
    --work)    WORK_DIR="$2"; shift 2 ;;
    --wheels)  WHEELS_DIR="$2"; shift 2 ;;
    --model)   MODEL_PATH="$2"; shift 2 ;;
    --tag)     TAG="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

MODEL_PATH=$(cd "$(dirname "$MODEL_PATH")" && pwd)/$(basename "$MODEL_PATH")
[[ -n "$WHEELS_DIR" ]] || WHEELS_DIR="$WORK_DIR/wheels_quant"
OUT_BASE="$WORK_DIR/$TAG"
mkdir -p "$OUT_BASE"/{quant,compiled,host,logs} "$WHEELS_DIR"

ensure_wheels() {
  if ! ls "$WHEELS_DIR"/ultralytics-8.3.0-*.whl >/dev/null 2>&1; then
    echo "[INFO] Downloading ultralytics==8.3.0 wheel into $WHEELS_DIR (no host install)..."
    python3 -m pip download --quiet --only-binary=:all: --no-deps \
      --dest "$WHEELS_DIR" -r "$REPO_DIR/quant/requirements_quant.txt"
  fi
}

run_step() {
  local log_name="$1"; shift
  ensure_wheels
  local log_file="$OUT_BASE/logs/${log_name}.log"
  echo "[RUN] $TAG/$log_name -> $log_file"
  set +e
  if [[ -d /opt/vitis_ai ]]; then
    # Already inside Vitis AI Docker container
    (
      set -e
      set +u
      source /opt/vitis_ai/conda/etc/profile.d/conda.sh
      conda activate vitis-ai-pytorch
      set -u
      export HOME=/tmp OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
      if [[ ! -d /tmp/vendor_quant/ultralytics ]]; then
        python -m pip install --quiet --no-index --no-deps --target /tmp/vendor_quant "$WHEELS_DIR"/ultralytics-8.3.0-py3-none-any.whl
      fi
      export PYTHONPATH="/tmp/vendor_quant:$REPO_DIR/quant"
      python "$REPO_DIR/quant/measure.py" "$@"
    ) > "$log_file" 2>&1
  else
    if [[ -n $(docker ps -q) ]]; then
      echo "[FAIL] Another Docker container is already running. Stop it first." >&2
      exit 1
    fi
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e OMP_NUM_THREADS=6 -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$REPO_DIR:/repo:ro" \
      -v "$DATASET_DIR:/dataset:ro" \
      -v "$WHEELS_DIR:/wheels:ro" \
      -v "$MODEL_PATH:/model_in.pt:ro" \
      -v "$OUT_BASE:/work" \
      --entrypoint /bin/bash "$IMAGE" -lc '
        set -e
        source /opt/vitis_ai/conda/etc/profile.d/conda.sh
        conda activate vitis-ai-pytorch
        python -m pip install --quiet --no-index --no-deps --target /tmp/vendor /wheels/ultralytics-8.3.0-py3-none-any.whl
        export PYTHONPATH=/tmp/vendor:/repo/quant
        python /repo/quant/measure.py "$@"
      ' bash "$@" > "$log_file" 2>&1
  fi
  local rc=$?
  set -e
  grep -E "^\[OK\]|^\[FAIL\]|^MEASURE|^CALIB |Compile done|Error|Traceback" "$log_file" || true
  if [[ $rc -ne 0 ]]; then
    echo "[FAIL] $TAG/$log_name failed (exit=$rc). See $log_file" >&2
    exit $rc
  fi
}

if [[ -d /opt/vitis_ai ]]; then
  R_REPO="$REPO_DIR"; R_DATA="$DATASET_DIR"; R_WORK="$OUT_BASE"; R_MODEL="$MODEL_PATH"
else
  R_REPO="/repo"; R_DATA="/dataset"; R_WORK="/work"; R_MODEL="/model_in.pt"
fi

ensure_state() {
  if [[ ! -f "$OUT_BASE/model_state.pt" ]]; then
    run_step convert python "$R_REPO/quant/convert_state.py" \
      --weights "$R_MODEL" --out "$R_WORK/model_state.pt"
  fi
}

for step in calib test compile host; do
  [[ "$STAGE" == "all" || "$STAGE" == "$step" ]] || continue
  case "$step" in
    calib)
      ensure_state
      run_step calib python "$R_REPO/quant/quant.py" calib \
        --state "$R_WORK/model_state.pt" \
        --calib-list "$R_REPO/calib/calib_list.txt" \
        --dataset "$R_DATA" \
        --out-dir "$R_WORK/quant"
      ;;
    test)
      ensure_state
      run_step test python "$R_REPO/quant/quant.py" test \
        --state "$R_WORK/model_state.pt" \
        --calib-list "$R_REPO/calib/calib_list.txt" \
        --dataset "$R_DATA" \
        --out-dir "$R_WORK/quant"
      ;;
    compile)
      run_step compile vai_c_xir \
        -x "$R_WORK/quant/RawHead_int.xmodel" \
        -a "$R_REPO/arch/arch.json" \
        -o "$R_WORK/compiled" \
        -n "$TAG"
      run_step check_xmodel python "$R_REPO/quant/check_xmodel.py" \
        --xmodel "$R_WORK/compiled/${TAG}.xmodel" \
        --arch "$R_REPO/arch/arch.json" \
        --out "$R_WORK/xmodel_structure.json"
      ;;
    host)
      ensure_state
      run_step host python "$R_REPO/quant/host_detect.py" \
        --weights "$R_MODEL" \
        --state "$R_WORK/model_state.pt" \
        --quant-dir "$R_WORK/quant" \
        --dataset "$R_DATA" \
        --out-dir "$R_WORK/host"
      ;;
  esac
done
