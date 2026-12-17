# Usage: source /workspace/ties.sh   (sets up everything for the TIES project)
[ -n "${VIRTUAL_ENV:-}" ] && type deactivate >/dev/null 2>&1 && deactivate
source /workspace/ties-env/bin/activate
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/workspace/hf
export UV_CACHE_DIR=/workspace/.uv-cache
export UV_PYTHON_INSTALL_DIR=/workspace/.uv-python
export WANDB_MODE=offline
export HF_DATASETS_TRUST_REMOTE_CODE=1
cd /workspace/ties-merging
