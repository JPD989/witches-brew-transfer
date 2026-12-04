#!/usr/bin/env bash
# Create a virtual environment with the dependencies.
#
#   bash setup_env.sh
#   source .venv/bin/activate
#
# If the machine already has a PyTorch module / conda env with CUDA, you can skip this and just
# `pip install -r requirements.txt` in that environment. Check the CUDA build of torch with:
#   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
