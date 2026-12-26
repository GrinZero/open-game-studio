#!/usr/bin/env bash
set -euo pipefail
ROOT="${SKINTOKENS_ROOT:-/content/skintokens-service}"
CACHE="${SKINTOKENS_CACHE:-$ROOT/cache}"
UPSTREAM=273b691d35989d71cd17ff2895fdc735097b92d1
FLASH=965c9212e6be33c821ee9f2b461564c5c91a2503
mkdir -p "$ROOT"
mkdir -p "$CACHE/wheels"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${MONSTER_UV_CACHE_DIR:-$ROOT/cache_local/uv}"
if [ "${MONSTER_UV_CACHE_SESSION:-0}" != 1 ]; then
  command -v uv >/dev/null || python -m pip install 'uv==0.9.5'
  UV_VERSION="$(uv --version | awk '{print $2}')"
  GPU_CAP_RAW="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || echo '12.0')"
  GPU_CAP_SM="${GPU_CAP_RAW/./}"
  CACHE_KEY="linux-x86_64-py311-torch291-cu130-sm${GPU_CAP_SM}-bpy4515-uv${UV_VERSION}-${UPSTREAM}-${FLASH}"
  exec python "$SCRIPT_DIR/uv_cache_session.py" run \
    --cache-dir "$UV_CACHE_DIR" --drive-root "$CACHE/uv_snapshots" --key "$CACHE_KEY" \
    -- bash "$0" "$@"
fi
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
GPU_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ')"
GPU_SM="${GPU_CAP/./}"
if [[ "$GPU_NAME" != *"6000 Blackwell"* ]]; then
  echo "警告：当前 GPU 为 ${GPU_NAME} (SM${GPU_SM})，非 G4 RTX 6000 Blackwell (SM120)；将按检测到的算力 SM${GPU_SM} 自动适配安装（Monster vNext 推荐本地/通用算力，无需强绑 G4）。" >&2
fi
command -v uv >/dev/null || python -m pip install 'uv==0.9.5'
if [ ! -d upstream/.git ]; then
  git clone https://github.com/VAST-AI-Research/SkinTokens.git upstream
fi
git -C upstream checkout "$UPSTREAM"
if [ ! -x "$ROOT/venv/bin/python" ]; then
  uv venv --python 3.11 --seed "$ROOT/venv"
fi
PY="$ROOT/venv/bin/python"
export CUDA_HOME=/usr/local/cuda
export PATH="$ROOT/venv/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=8 NVCC_THREADS=2 FLASH_ATTN_CUDA_ARCHS="${GPU_SM:-120}" TORCH_CUDA_ARCH_LIST="${GPU_CAP:-12.0}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE
TORCH_REQUIREMENT="torch==2.9.1"
TORCH_WHEEL_NAME='torch-2.9.1+cu130-cp311-cp311-manylinux_2_28_x86_64.whl'
TORCH_DRIVE_WHEEL="$CACHE/wheels/py311-torch291-cu130/$TORCH_WHEEL_NAME"
# Recovery downloads may originate from a local wheel rather than an index URL.
# Keep that verified wheel reusable even when uv's URL cache key differs next boot.
if [ -f "$TORCH_DRIVE_WHEEL" ]; then
  mkdir -p "$ROOT/dependency_wheels"
  TORCH_LOCAL_WHEEL="$ROOT/dependency_wheels/$TORCH_WHEEL_NAME"
  cp "$TORCH_DRIVE_WHEEL" "$TORCH_LOCAL_WHEEL"
  if printf '%s  %s\n' f40778951ca1533dc634b3842392641fa0b641181ff2f71d62728ef33cc36a5c "$TORCH_LOCAL_WHEEL" | sha256sum --check --status; then
    TORCH_REQUIREMENT="$TORCH_LOCAL_WHEEL"
  else
    echo 'Cached Torch wheel failed the official digest check; using the pinned upstream index.' >&2
  fi
fi
uv pip install --python "$PY" "$TORCH_REQUIREMENT" torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$PY" -r upstream/requirements.txt \
  transformers==4.57.6 diffusers==0.35.2 gradio==5.49.1 \
  numpy==1.26.4 scipy==1.15.3 scikit-image==0.24.0 threadpoolctl==3.6.0 opencv-python-headless==4.11.0.86 bpy==4.5.15 lightning==2.5.5 ninja packaging psutil wheel setuptools
if [ ! -f flash-ready ]; then
  WHEEL_DIR="$CACHE/wheels/py311-torch291-cu130-sm${GPU_SM:-120}-$FLASH"
  mkdir -p "$WHEEL_DIR"
  if ! compgen -G "$WHEEL_DIR/flash_attn*.whl" > /dev/null; then
    if [ ! -d flash-src/.git ]; then
      git clone --filter=blob:none https://github.com/Dao-AILab/flash-attention.git flash-src
    fi
    git -C flash-src checkout "$FLASH"
    git -C flash-src submodule update --init --recursive
    "$PY" -m pip wheel --no-deps --no-build-isolation "$ROOT/flash-src" --wheel-dir "$WHEEL_DIR"
  fi
  uv pip install --python "$PY" "$WHEEL_DIR"/flash_attn*.whl
  "$PY" - <<'PY'
import torch
from flash_attn import flash_attn_func
from torch.nn.functional import scaled_dot_product_attention
cap = torch.cuda.get_device_capability()
assert cap >= (8, 0), f'FlashAttention-2 requires SM80+, detected {cap}'
q = torch.randn(1, 64, 4, 64, device='cuda', dtype=torch.bfloat16)
out = flash_attn_func(q, q, q)
ref = scaled_dot_product_attention(q.transpose(1,2), q.transpose(1,2), q.transpose(1,2)).transpose(1,2)
torch.testing.assert_close(out, ref, atol=.03, rtol=.03)
assert torch.isfinite(out).all()
print(f'CUDA SM{cap[0]}{cap[1]} BF16 FlashAttention verified:', torch.cuda.get_device_name())
PY
  touch flash-ready
fi
# The Blender helper deserializes local tensors; it must only listen on loopback.
"$PY" - <<'PY'
from pathlib import Path
p = Path('upstream/src/server/bpy_server.py')
s = p.read_text()
s = s.replace("host='0.0.0.0'", "host='127.0.0.1'")
p.write_text(s)
# Upstream clears indices 0..989 even on smaller parts (e.g. hair).
# Keep the parser index guard across bpy versions.
p = Path('upstream/src/rig_package/parser/bpy.py')
s = p.read_text()
old = 'ob.vertex_groups[name].remove(range(990))'
new = 'ob.vertex_groups[name].remove(range(len(ob.data.vertices)))'
assert old in s or new in s, 'Upstream vertex-group cleanup changed; inspect before patching'
p.write_text(s.replace(old, new))
PY
cd upstream
if [ "$CACHE" != "$ROOT/cache" ]; then
  for name in experiments models; do
    mkdir -p "$CACHE/$name"
    if [ ! -e "$name" ]; then ln -s "$CACHE/$name" "$name"; fi
  done
fi
"$PY" download.py --model
cd "$ROOT"
uv pip freeze --python "$PY" > installed-packages.txt
"$PY" - <<'PY'
import json, torch, platform, subprocess, sys, bpy
from pathlib import Path
sys.path.insert(0, str(Path('upstream').resolve()))
import demo
Path('ready.json').write_text(json.dumps({
    'gpu': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
    'vram_gib': torch.cuda.get_device_properties(0).total_memory / 2**30,
    'python': platform.python_version(), 'torch': torch.__version__, 'bpy': bpy.app.version_string.split()[0],
    'upstream': subprocess.check_output(['git', '-C', 'upstream', 'rev-parse', 'HEAD'], text=True).strip(),
}, indent=2))
print(Path('ready.json').read_text())
PY
