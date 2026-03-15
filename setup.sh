#!/usr/bin/env bash
# =============================================================================
# setup.sh — Environment setup for Diabetic Retinopathy Detection
# =============================================================================
# Usage: bash setup.sh
# Tested on: Ubuntu 20.04+, macOS 12+
# Requires: Python 3.9+, CUDA 11.8+ (for GPU training)
# =============================================================================

set -euo pipefail

# ── Colour helpers ────────────────────────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log_info()    { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warning() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# ── Check Python version ─────────────────────────────────────────────────────
log_info "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
REQUIRED_MAJOR=3
REQUIRED_MINOR=9

MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$MAJOR" -lt "$REQUIRED_MAJOR" ] || \
   ([ "$MAJOR" -eq "$REQUIRED_MAJOR" ] && [ "$MINOR" -lt "$REQUIRED_MINOR" ]); then
    log_error "Python $REQUIRED_MAJOR.$REQUIRED_MINOR+ required. Found $PYTHON_VERSION."
fi
log_info "Python $PYTHON_VERSION detected ✓"

# ── Create virtual environment ───────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    log_info "Creating virtual environment in .venv/ ..."
    python3 -m venv .venv
fi

log_info "Activating virtual environment..."
# shellcheck disable=SC1091
source .venv/bin/activate

# ── Upgrade pip ──────────────────────────────────────────────────────────────
log_info "Upgrading pip..."
pip install --upgrade pip setuptools wheel --quiet

# ── Detect CUDA availability ──────────────────────────────────────────────────
log_info "Detecting CUDA availability..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
    log_info "CUDA $CUDA_VERSION detected — installing GPU-enabled PyTorch"
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --quiet
else
    log_warning "CUDA not found — installing CPU-only PyTorch (training will be slow)"
    pip install torch torchvision torchaudio --quiet
fi

# ── Install project requirements ─────────────────────────────────────────────
log_info "Installing project requirements..."
pip install -r requirements.txt --quiet

# ── Create output directories ────────────────────────────────────────────────
log_info "Creating output directories..."
mkdir -p outputs/checkpoints outputs/predictions
touch outputs/checkpoints/.gitkeep outputs/predictions/.gitkeep

# ── Create __init__.py files for package imports ─────────────────────────────
log_info "Initialising Python packages..."
for pkg in datasets preprocessing models ensemble training evaluation explainability inference api visualization; do
    touch "$pkg/__init__.py"
done

# ── Verify critical imports ───────────────────────────────────────────────────
log_info "Verifying critical imports..."
python3 -c "
import torch, torchvision, timm, cv2, albumentations, sklearn, flask
print(f'  torch       : {torch.__version__}')
print(f'  torchvision : {torchvision.__version__}')
print(f'  timm        : {timm.__version__}')
print(f'  opencv      : {cv2.__version__}')
print(f'  cuda_avail  : {torch.cuda.is_available()}')
" || log_error "Import check failed. Check requirements.txt."

log_info "Setup complete! ✓"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Next steps:"
echo "  1. source .venv/bin/activate"
echo "  2. Follow data/dataset_instructions.md to download data"
echo "  3. bash scripts/train_model.sh"
echo "  4. python api/app.py"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
