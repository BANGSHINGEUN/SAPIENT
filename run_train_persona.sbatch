#!/bin/bash
#SBATCH --job-name=train_persona
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_%j.out
#SBATCH --error=logs/train_persona_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
# diagnostic only — must not abort the job (set -e) if a node mis-reports GPUs
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# MINIMAL SMOKE: 1 training epoch (101), then eval+save once. Verifies the full
# pipeline end-to-end (train step -> persona eval -> checkpoint save) cheaply.
# Scale up sample_times/num_rollouts/max_steps/persona_eval_size after this works.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 --max_steps 101 \
    --sample_times 1 --num_rollouts 1 \
    --eval_num 1 --save_num 1 \
    --llm_model gpt-5-nano --persona_eval_size 1 \
    --wandb --wandb_run_name persona_smoke

echo "Done: $(date)"
