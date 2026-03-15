#!/usr/bin/env bash
# =============================================================================
# scripts/train_model.sh
# Full training pipeline for all three ensemble models.
# =============================================================================
# Usage:
#   bash scripts/train_model.sh
#   bash scripts/train_model.sh --skip_resnet --skip_densenet
# =============================================================================

set -euo pipefail

# ── Defaults ─────────────────────────────────────────────────────────────────
CONFIG="configs/training_config.yaml"
DATA_DIR="data/aptos2019"
OUTPUT_DIR="outputs/"
SKIP_EFFICIENTNET=false
SKIP_RESNET=false
SKIP_DENSENET=false
EPOCHS=50
BATCH_SIZE=32

# ── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)         CONFIG="$2";    shift 2 ;;
        --data_dir)       DATA_DIR="$2";  shift 2 ;;
        --output_dir)     OUTPUT_DIR="$2"; shift 2 ;;
        --epochs)         EPOCHS="$2";    shift 2 ;;
        --batch_size)     BATCH_SIZE="$2"; shift 2 ;;
        --skip_efficientnet) SKIP_EFFICIENTNET=true; shift ;;
        --skip_resnet)    SKIP_RESNET=true;    shift ;;
        --skip_densenet)  SKIP_DENSENET=true;  shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Colour helpers ────────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'

log_step() { echo -e "\n${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; }
log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }

START_TIME=$(date +%s)

log_step
echo -e "${GREEN}  Diabetic Retinopathy Detection — Training Pipeline${NC}"
log_step

log_info "Config:     $CONFIG"
log_info "Data dir:   $DATA_DIR"
log_info "Output dir: $OUTPUT_DIR"
log_info "Epochs:     $EPOCHS"
log_info "Batch size: $BATCH_SIZE"

# ── Activate virtual environment ──────────────────────────────────────────────
if [ -f ".venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
    log_info "Virtual environment activated."
fi

# ── Check data directory ─────────────────────────────────────────────────────
if [ ! -d "$DATA_DIR" ]; then
    log_warn "Data directory not found: $DATA_DIR"
    log_warn "Please follow data/dataset_instructions.md to download the dataset."
    exit 1
fi

# ── Create output directory ───────────────────────────────────────────────────
mkdir -p "$OUTPUT_DIR/checkpoints" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/predictions"

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1: Train EfficientNet-B4
# ═════════════════════════════════════════════════════════════════════════════
if [ "$SKIP_EFFICIENTNET" = false ]; then
    log_step
    log_info "STEP 1 / 3: Training EfficientNet-B4 (primary model)..."
    log_step

    python training/train.py \
        --config     "$CONFIG"     \
        --model      efficientnet  \
        --data_dir   "$DATA_DIR"   \
        --output_dir "$OUTPUT_DIR" \
        --epochs     "$EPOCHS"     \
        --batch_size "$BATCH_SIZE"

    if [ -f "$OUTPUT_DIR/checkpoints/best_efficientnet.pth" ]; then
        log_info "✓ EfficientNet-B4 training complete."
    else
        log_warn "EfficientNet checkpoint not found. Training may have failed."
    fi
else
    log_warn "Skipping EfficientNet-B4 training (--skip_efficientnet)."
fi

# ═════════════════════════════════════════════════════════════════════════════
# STEP 2: Train ResNet50
# ═════════════════════════════════════════════════════════════════════════════
if [ "$SKIP_RESNET" = false ]; then
    log_step
    log_info "STEP 2 / 3: Training ResNet50 (ensemble member)..."
    log_step

    python training/train.py \
        --config     "$CONFIG"     \
        --model      resnet50      \
        --data_dir   "$DATA_DIR"   \
        --output_dir "$OUTPUT_DIR" \
        --epochs     "$EPOCHS"     \
        --batch_size "$BATCH_SIZE"

    if [ -f "$OUTPUT_DIR/checkpoints/best_resnet50.pth" ]; then
        log_info "✓ ResNet50 training complete."
    else
        log_warn "ResNet50 checkpoint not found."
    fi
else
    log_warn "Skipping ResNet50 training (--skip_resnet)."
fi

# ═════════════════════════════════════════════════════════════════════════════
# STEP 3: Train DenseNet121
# ═════════════════════════════════════════════════════════════════════════════
if [ "$SKIP_DENSENET" = false ]; then
    log_step
    log_info "STEP 3 / 3: Training DenseNet121 (ensemble member)..."
    log_step

    python training/train.py \
        --config     "$CONFIG"      \
        --model      densenet121    \
        --data_dir   "$DATA_DIR"    \
        --output_dir "$OUTPUT_DIR"  \
        --epochs     "$EPOCHS"      \
        --batch_size "$BATCH_SIZE"

    if [ -f "$OUTPUT_DIR/checkpoints/best_densenet121.pth" ]; then
        log_info "✓ DenseNet121 training complete."
    else
        log_warn "DenseNet121 checkpoint not found."
    fi
else
    log_warn "Skipping DenseNet121 training (--skip_densenet)."
fi

# ═════════════════════════════════════════════════════════════════════════════
# STEP 4: Ensemble evaluation
# ═════════════════════════════════════════════════════════════════════════════
log_step
log_info "STEP 4: Running ensemble evaluation on validation set..."
log_step

EFF_CKPT="$OUTPUT_DIR/checkpoints/best_efficientnet.pth"
RES_CKPT="$OUTPUT_DIR/checkpoints/best_resnet50.pth"
DEN_CKPT="$OUTPUT_DIR/checkpoints/best_densenet121.pth"

if [ -f "$EFF_CKPT" ]; then
    python inference/predict.py \
        --config     "$CONFIG"    \
        --data_dir   "$DATA_DIR/test_images" \
        --output     "$OUTPUT_DIR/predictions/test_predictions.csv" \
        --ensemble   \
        --tta        \
        --batch_size "$BATCH_SIZE"

    log_info "✓ Ensemble predictions saved."
else
    log_warn "Skipping ensemble eval — no checkpoints found."
fi

# ─── Summary ─────────────────────────────────────────────────────────────────
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINS=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))

log_step
echo -e "${GREEN}  ✓ Training pipeline complete!${NC}"
echo -e "  Total time: ${HOURS}h ${MINS}m ${SECS}s"
echo ""
echo "  Checkpoints:"
for f in "$OUTPUT_DIR"/checkpoints/best_*.pth; do
    [ -f "$f" ] && echo "    ✓ $f"
done
echo ""
echo "  Next steps:"
echo "    python api/app.py --model_dir $OUTPUT_DIR/checkpoints"
log_step
