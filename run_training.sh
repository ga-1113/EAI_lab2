#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python prepare_server.py "$@"
log_dir="logs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$log_dir"

for stage in sparsity_train modelprune train_prune_model; do
    echo "Running $stage; log: $log_dir/$stage.log"
    python -u "server_notebooks/$stage.py" 2>&1 | tee "$log_dir/$stage.log"
done

echo "Training complete: checkpoints/model_prune_finetune.pth"
echo "Next: use the export environment and run export_onnx.py."
