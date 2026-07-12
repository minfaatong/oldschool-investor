#!/usr/bin/env bash
set -euo pipefail

# ──────────────────────────────────────────────
# Oldschool Investor — One-shot setup script
# ──────────────────────────────────────────────

REPO="minfaatong/oldschool-investor"
BRANCH="${BRANCH:-main}"
MODEL_URL="https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
MODEL_DIR="${MODEL_DIR:-$HOME/Documents/llama-cpp-models}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/Documents/oldschool-investor}"
PYTHON="${PYTHON:-python3}"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${CYAN}  📚 Oldschool Investor — Setup${NC}"
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# ── 1. Check Python ──
echo -e "${YELLOW}[1/5]${NC} Checking Python..."
if ! command -v "$PYTHON" &>/dev/null; then
    echo "Error: Python not found. Install Python 3.10+ first."
    exit 1
fi
PY_VER=$($PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "  Found Python $PY_VER"
if [[ "$(echo "$PY_VER" | cut -d. -f1)" -lt 3 ]] || { [[ "$(echo "$PY_VER" | cut -d. -f1)" -eq 3 ]] && [[ "$(echo "$PY_VER" | cut -d. -f2)" -lt 10 ]]; }; then
    echo "Error: Python 3.10+ required (got $PY_VER)."
    exit 1
fi

# ── 2. Clone / update repo ──
echo -e "${YELLOW}[2/5]${NC} Fetching Oldschool Investor..."
if [ -d "$INSTALL_DIR/.git" ]; then
    echo "  Updating existing install at $INSTALL_DIR..."
    cd "$INSTALL_DIR" && git pull --ff-only origin "$BRANCH" 2>/dev/null || true
else
    echo "  Cloning to $INSTALL_DIR..."
    git clone --branch "$BRANCH" --depth 1 "https://github.com/$REPO.git" "$INSTALL_DIR"
fi
cd "$INSTALL_DIR"

# ── 3. Install Python dependencies ──
echo -e "${YELLOW}[3/5]${NC} Installing Python dependencies..."
$PYTHON -m pip install --upgrade pip -q
$PYTHON -m pip install -r requirements.txt 2>/dev/null || {
    # No requirements.txt yet — install core deps directly
    $PYTHON -m pip install -q \
        chromadb \
        sentence-transformers \
        llama-cpp-python \
        flask \
        flask-cors \
        weasyprint \
        pyyaml \
        markdown-it-py \
        requests \
        yfinance
}
echo "  Done."

# ── 4. Download default model ──
echo -e "${YELLOW}[4/5]${NC} Downloading default model (Qwen2.5-1.5B)..."
mkdir -p "$MODEL_DIR"
MODEL_PATH="$MODEL_DIR/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
if [ -f "$MODEL_PATH" ]; then
    echo "  Model already exists at $MODEL_PATH — skipping."
else
    echo "  Downloading (~1.1 GB) from HuggingFace..."
    echo "  URL: $MODEL_URL"
    if command -v curl &>/dev/null; then
        curl -L --progress-bar "$MODEL_URL" -o "$MODEL_PATH"
    elif command -v wget &>/dev/null; then
        wget --progress=bar:force "$MODEL_URL" -O "$MODEL_PATH"
    else
        echo "  Warning: neither curl nor wget found. Download manually:"
        echo "  $MODEL_URL"
        echo "  → Save to $MODEL_PATH"
    fi
    echo "  Model saved to $MODEL_PATH"
fi

# ── 5. Create default config ──
echo -e "${YELLOW}[5/5]${NC} Creating default config..."
CONFIG="$INSTALL_DIR/config.yaml"
if [ ! -f "$CONFIG" ]; then
    cat > "$CONFIG" << 'CFG'
model:
  path: ~/Documents/llama-cpp-models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
  gpu_layers: 0
output:
  lang: en
CFG
    echo "  Created $CONFIG"
else
    echo "  Config already exists — keeping as-is."
fi

# ── Done ──
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  ✅ Oldschool Investor is ready!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "  Web UI:    cd $INSTALL_DIR && python3 web/app.py"
echo "  CLI:       cd $INSTALL_DIR && python3 analyze.py SCHD BAC"
echo "  Config:    $CONFIG"
echo "  Model:     $MODEL_PATH"
echo ""
echo "  Then open http://localhost:7376 in your browser."
echo ""
