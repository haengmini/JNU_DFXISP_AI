#!/usr/bin/env bash
# =============================================================================
# run_train.sh -- Chapter 3 demo training pipeline inside Vitis AI CPU Docker
# Usage: bash train/run_train.sh prepare|check|train|all [--dataset DIR] [--work DIR] [--wheels DIR] [--epochs N]
# =============================================================================
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash train/run_train.sh <prepare|check|train|all> [options]

Options:
  --dataset DIR   Dataset root containing LOD_test/ and PASCAL_test/ (default: $AI_DATASET or <repo>/dataset)
  --work DIR      Working output directory (default: $AI_WORK or <repo>/work)
  --wheels DIR    Directory containing pinned wheels (default: <work>/wheels_train; auto-downloaded if missing)
  --epochs N      Number of demo training epochs (default: 3)
  --batch N       Batch size (default: 4)
  -h, --help      Show this help message
EOF
}

if [[ $# -lt 1 ]]; then usage >&2; exit 2; fi
case "$1" in
  -h|--help) usage; exit 0 ;;
  prepare|check|train|all) STAGE="$1"; shift ;;
  *) echo "Unknown stage: $1" >&2; usage >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
DATASET_DIR="${AI_DATASET:-$REPO_DIR/dataset}"
WORK_DIR="${AI_WORK:-$REPO_DIR/work}"
WHEELS_DIR="${AI_TRAIN_WHEELS:-}"
EPOCHS=3
BATCH=4
IMAGE="${VITIS_AI_IMAGE:-xilinx/vitis-ai-pytorch-cpu:latest}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET_DIR="$2"; shift 2 ;;
    --work)    WORK_DIR="$2"; shift 2 ;;
    --wheels)  WHEELS_DIR="$2"; shift 2 ;;
    --epochs)  EPOCHS="$2"; shift 2 ;;
    --batch)   BATCH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$WHEELS_DIR" ]] || WHEELS_DIR="$WORK_DIR/wheels_train"
mkdir -p "$WORK_DIR/logs" "$WHEELS_DIR"

ensure_wheels() {
  if ! ls "$WHEELS_DIR"/ultralytics-8.2.103-*.whl >/dev/null 2>&1; then
    echo "[INFO] Downloading pinned training wheels into $WHEELS_DIR (no host install)..."
    python3 -m pip download --quiet --only-binary=:all: --no-deps \
      --dest "$WHEELS_DIR" -r "$REPO_DIR/train/requirements_train.txt"
  fi
}

run_step() {
  local log_name="$1"; shift
  local log_file="$WORK_DIR/logs/$log_name.log"
  ensure_wheels
  echo "[RUN] $log_name -> $log_file"
  set +e
  if [[ -d /opt/vitis_ai ]]; then
    # Already inside Vitis AI Docker container
    (
      set -e
      set +u
      source /opt/vitis_ai/conda/etc/profile.d/conda.sh
      conda activate vitis-ai-pytorch
      set -u
      export HOME=/tmp OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=True ULTRALYTICS_OFFLINE=1
      if [[ ! -d /tmp/vendor_train/ultralytics ]]; then
        python -m pip install --quiet --no-index --no-deps --target /tmp/vendor_train "$WHEELS_DIR"/*.whl
      fi
      export PYTHONPATH=/tmp/vendor_train
      python "$REPO_DIR/quant/measure.py" "$@"
    ) > "$log_file" 2>&1
  else
    if [[ -n $(docker ps -q) ]]; then
      echo "[FAIL] Another Docker container is already running. Stop it first." >&2
      exit 1
    fi
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e OMP_NUM_THREADS=6 -e PYTHONDONTWRITEBYTECODE=1 \
      -e YOLO_OFFLINE=True -e ULTRALYTICS_OFFLINE=1 \
      -v "$REPO_DIR:/repo:ro" \
      -v "$DATASET_DIR:/dataset:ro" \
      -v "$WHEELS_DIR:/wheels:ro" \
      -v "$WORK_DIR:/work" \
      --entrypoint /bin/bash "$IMAGE" -lc '
        set -e
        source /opt/vitis_ai/conda/etc/profile.d/conda.sh
        conda activate vitis-ai-pytorch
        python -m pip install --quiet --no-index --no-deps --target /tmp/vendor /wheels/*.whl
        export PYTHONPATH=/tmp/vendor
        python /repo/quant/measure.py "$@"
      ' bash "$@" > "$log_file" 2>&1
  fi
  local rc=$?
  set -e
  grep -E "^\[OK\]|^\[FAIL\]|^MEASURE|Transferred|Error|Traceback" "$log_file" || true
  if [[ $rc -ne 0 ]]; then
    echo "[FAIL] $log_name failed (exit=$rc). See $log_file" >&2
    exit $rc
  fi
}

if [[ -d /opt/vitis_ai ]]; then
  R_REPO="$REPO_DIR"; R_DATA="$DATASET_DIR"; R_WORK="$WORK_DIR"
else
  R_REPO="/repo"; R_DATA="/dataset"; R_WORK="/work"
fi

for step in prepare check train; do
  [[ "$STAGE" == "all" || "$STAGE" == "$step" ]] || continue
  case "$step" in
    prepare)
      run_step train_prepare python "$R_REPO/train/prepare_demo_data.py" \
        --dataset "$R_DATA" \
        --train-list "$R_REPO/train/train_list.txt" \
        --val-list "$R_REPO/train/val_list.txt" \
        --out "$R_WORK/demo_data"
      ;;
    check)
      run_step train_check python "$R_REPO/train/train_demo.py" \
        --mode check --weights "$R_REPO/models/yolov8n/yolov8n.pt"
      ;;
    train)
      run_step train_run python "$R_REPO/train/train_demo.py" \
        --mode train \
        --weights "$R_REPO/models/yolov8n/yolov8n.pt" \
        --data "$R_WORK/demo_data/data.yaml" \
        --out "$R_WORK/train_demo" \
        --epochs "$EPOCHS" --batch "$BATCH"
      ;;
  esac
done
