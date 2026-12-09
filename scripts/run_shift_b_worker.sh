#!/usr/bin/env bash
set -euo pipefail

# Run from the exact staged source and keep all artifacts under the supplied AFS root.
root=$(realpath "$1")
shift
module=$1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_HOME="$root/torch-cache"
umask 002
mkdir -p "$root/artifacts" "$root/logs"
exec > >(tee -a "$root/logs/${SHIFT_B_JOB:-$module}.log") 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

(
    flock 9
    if [ ! -f "$root/env/.ready" ]; then
        python3 -m venv --system-site-packages "$root/env"
        "$root/env/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
        "$root/env/bin/python" -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
        touch "$root/env/.ready"
    fi
    if [ "$module" = cifar ]; then
        mkdir -p "$root/data"
        if [ ! -f "$root/data/cifar-10-batches-py/data_batch_5" ]; then
            curl --fail --location --retry 3 --connect-timeout 15 \
                https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz \
                --output "$root/data/cifar-10-python.tar.gz.part"
            # Stage only the five official training batches.
            tar --no-same-owner --no-same-permissions -xzf "$root/data/cifar-10-python.tar.gz.part" -C "$root/data" \
                cifar-10-batches-py/data_batch_{1,2,3,4,5}
        fi
        "$root/env/bin/python" -c 'from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3; FeatureExtractorInceptionV3("inception-v3-compat", ["2048"])'
    fi
) 9>"$root/bootstrap.lock"

exec "$root/env/bin/python" scripts/run_shift_b.py "$@" --root "$root/artifacts" --cifar-root "$root/data"
