#!/usr/bin/env bash
# Run once: bash setup.sh
set -e

echo "==> Creating virtual environment (.venv)..."
python3 -m venv .venv

echo "==> Activating..."
source .venv/bin/activate

echo "==> Installing packages..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "==> Registering Jupyter kernel..."
python -m ipykernel install --user --name ajax-hackathon --display-name "Ajax Hackathon"

echo ""
echo "Done. Next steps:"
echo "  source .venv/bin/activate"
echo "  jupyter notebook"
echo ""
echo "In VS Code: select interpreter '.venv/bin/python' (Cmd/Ctrl+Shift+P -> Python: Select Interpreter)"
