#!/bin/bash
# CassaCare – Full Setup Script (Mac/Linux compatible)
set -e
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'
ok()   { echo -e "${GREEN}✅  $1${RESET}"; }
warn() { echo -e "${YELLOW}⚠️   $1${RESET}"; }
step() { echo -e "\n${CYAN}${BOLD}▶ $1${RESET}"; }
err()  { echo -e "${RED}❌  $1${RESET}"; exit 1; }

echo -e "${BOLD}"
echo "  ╔════════════════════════════════════════════╗"
echo "  ║  CassaCare – Cassava Disease Detection     ║"
echo "  ║  Muni University · Faculty of Technoscience║"
echo "  ╚════════════════════════════════════════════╝"
echo -e "${RESET}"

# ── 1. Python check ───────────────────────────────────────────────────────────
step "Checking Python"
PYTHON=$(command -v python3 || command -v python)
[ -z "$PYTHON" ] && err "Python 3 not found. Install from https://python.org"
PY_VER=$("$PYTHON" --version 2>&1 | awk '{print $2}')
ok "Found Python $PY_VER at $PYTHON"

# ── 2. Virtual environment ────────────────────────────────────────────────────
step "Setting up virtual environment"
VENV_DIR="$(pwd)/venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "  Creating venv at $VENV_DIR …"
    "$PYTHON" -m venv "$VENV_DIR"
    ok "Virtual environment created"
else
    ok "Virtual environment already exists – reusing"
fi

# Activate venv
source "$VENV_DIR/bin/activate"
ok "Virtual environment activated"

# Use the venv python from here on
PYTHON="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

# ── 3. Install dependencies ───────────────────────────────────────────────────
step "Installing Python dependencies"
"$PIP" install --upgrade pip --quiet
"$PIP" install \
    flask \
    werkzeug \
    numpy \
    Pillow \
    scikit-learn \
    joblib \
    matplotlib \
    seaborn \
    kaggle \
    --quiet
ok "All dependencies installed"

# ── 4. Dataset ────────────────────────────────────────────────────────────────
step "Dataset setup"
DATA_DIR="data/cassava-image-dataset"

if [ -d "$DATA_DIR/train" ]; then
    warn "Dataset already at $DATA_DIR – skipping download"
else
    # Check kaggle credentials
    if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "$KAGGLE_USERNAME" ]; then
        echo ""
        warn "Kaggle credentials not found!"
        echo ""
        echo "  ── Setup Kaggle API (one time only) ─────────────────"
        echo "  1. Go to: https://www.kaggle.com/account"
        echo "  2. Scroll to 'API' section → click 'Create New Token'"
        echo "  3. This downloads kaggle.json to your Downloads folder"
        echo "  4. Run these commands:"
        echo ""
        echo "     mkdir -p ~/.kaggle"
        echo "     mv ~/Downloads/kaggle.json ~/.kaggle/"
        echo "     chmod 600 ~/.kaggle/kaggle.json"
        echo ""
        echo "  5. Then re-run: bash setup.sh"
        echo ""
        echo "  ── OR download manually ──────────────────────────────"
        echo "  1. Visit: https://www.kaggle.com/datasets/visalakshiiyer/cassava-image-dataset"
        echo "  2. Click Download → save the ZIP"
        echo "  3. Run:"
        echo "     mkdir -p data"
        echo "     unzip ~/Downloads/cassava-image-dataset.zip -d data/cassava-image-dataset"
        echo "  4. Then re-run: bash setup.sh"
        echo ""
        deactivate 2>/dev/null || true
        exit 1
    fi

    mkdir -p data
    echo "  Downloading from Kaggle (may take a few minutes) …"
    "$VENV_DIR/bin/kaggle" datasets download \
        visalakshiiyer/cassava-image-dataset \
        --path data/ --unzip --quiet
    ok "Dataset downloaded and extracted"
fi

# Auto-detect if extracted into a subdirectory
if [ ! -d "$DATA_DIR/train" ]; then
    INNER=$(find data -name "train" -type d 2>/dev/null | head -1)
    if [ -n "$INNER" ]; then
        DATA_DIR=$(dirname "$INNER")
        warn "Dataset found at $DATA_DIR"
    else
        err "Could not find train/ folder. Check dataset structure."
    fi
fi

# Show counts
echo "  Dataset splits found:"
for SPLIT in train validation val test; do
    SPATH="$DATA_DIR/$SPLIT"
    if [ -d "$SPATH" ]; then
        COUNT=$(find "$SPATH" -type f \( -iname "*.jpg" -o -iname "*.png" -o -iname "*.jpeg" \) | wc -l | tr -d ' ')
        echo "    $SPLIT/  →  $COUNT images"
    fi
done
ok "Dataset verified"

# ── 5. Train ──────────────────────────────────────────────────────────────────
step "Training ML models"
echo "  Models: SVM (GridSearchCV) · Decision Tree · Linear Regression"
echo "  Includes: data augmentation + 5-fold cross-validation"
echo "  ⏱  Estimated time: 10–30 min depending on your machine"
echo ""
"$PYTHON" ml/train.py --data "$DATA_DIR"
ok "Training complete"

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
step "Model evaluation report"
"$PYTHON" ml/evaluate.py
ok "Metrics printed — confusion matrix PNGs saved in models/"

# ── 7. Launch ─────────────────────────────────────────────────────────────────
step "Launching CassaCare web app"
echo ""
echo -e "  ${BOLD}${GREEN}🌿 Open in your browser:  http://localhost:5000${RESET}"
echo ""
echo "  Pages available:"
echo "    /           Home + statistics"
echo "    /diagnose   Upload leaf image → diagnosis
echo "    /extension  Extension officer contacts"
echo "    /offline    Printable field guide"
echo "    /dashboard  Charts and analytics"
echo ""
echo "  Press Ctrl+C to stop the server"
echo ""
"$PYTHON" app.py