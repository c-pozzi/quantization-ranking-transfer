#!/usr/bin/env bash
# Set up the project venv on the GCP L4 VM (Deep Learning VM, Ubuntu 22.04, CUDA 12.9).
# Run from the project root: bash scripts/setup_vm.sh
set -euo pipefail

# The Deep Learning image ships without ensurepip
# and without Python headers / g++ (Triton and torch inductor compile at vLLM startup)
dpkg -s python3.10-venv python3.10-dev g++ >/dev/null 2>&1 || sudo apt-get install -y -qq python3.10-venv python3.10-dev g++

python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
# CUDA torch (the image's driver supports CUDA 12.9)
.venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu129
# aihwkit 1.2.0 has no cp310 wheel; 1.1.0 does. Its C++ tiles are ABI-incompatible
# with recent torch, so only the Torch* tiles are used (they run on CUDA too).
.venv/bin/pip install -q aihwkit==1.1.0 transformers accelerate safetensors compressed-tensors datasets

.venv/bin/python - <<'EOF'
import torch, aihwkit
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("aihwkit", aihwkit.__version__)
EOF

# Track A uses two envs: no llmcompressor release resolves together with
# vllm 0.31 (vllm pins compressed-tensors==0.17.0, llmcompressor 0.14 needs 0.19).
#   .venv-gpu    vLLM + lm-eval   (serving / evaluation)
#   .venv-quant  llmcompressor    (producing checkpoints)
python3 -m venv .venv-gpu
.venv-gpu/bin/pip install -q --upgrade pip
.venv-gpu/bin/pip install -q --only-binary=vllm "vllm==0.31.0"
.venv-gpu/bin/pip install -q "compressed-tensors==0.17.0" "vllm==0.31.0" lm-eval datasets ninja

python3 -m venv .venv-quant
.venv-quant/bin/pip install -q --upgrade pip
.venv-quant/bin/pip install -q "llmcompressor==0.14.0.1" datasets
