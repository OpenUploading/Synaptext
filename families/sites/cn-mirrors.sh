# Package and model mirrors for machines in mainland China, sourced by families/lib/workspace.sh when
# SYNAPTEXT_SITE=cn-mirrors (or by a site file that wants them). Each value can still be overridden on its own.
# Why: download.pytorch.org can answer 403 from there, and pypi.org, huggingface.co and the GitHub Python builds are
# slow or stall. uv checks every Python archive against the sha256 in its own metadata, and the HF files the scripts
# fetch are checked against the hub's hashes, so a mirror cannot swap content.
export PYPI_INDEX="${PYPI_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"
export TORCH_CU111_LINKS="${TORCH_CU111_LINKS:-https://mirrors.aliyun.com/pytorch-wheels/cu111/}"
export TORCH_CU113_LINKS="${TORCH_CU113_LINKS:-https://mirrors.aliyun.com/pytorch-wheels/cu113/}"
export TORCH_CU126_LINKS="${TORCH_CU126_LINKS:-https://mirrors.aliyun.com/pytorch-wheels/cu126/}"
export UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-https://registry.npmmirror.com/-/binary/python-build-standalone}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export ZUCO_HF_MIRROR="${ZUCO_HF_MIRROR:-https://hf-mirror.com}"
