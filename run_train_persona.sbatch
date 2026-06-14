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

export PYTHONUNBUFFERED=1   # stream stdout live so dialog/progress show in .out

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
# diagnostic only — must not abort the job (set -e) if a node mis-reports GPUs
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# Post-training from baseline epoch 100. ~13-14h of work; capped at 12h SLURM
# limit -> reaches ~epoch 126-130. save_num=5 -> checkpoints at 105,110,...,125
# (baseline epoch-100.tar untouched). eval every 5 epochs over 10 test tuples.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 --max_steps 150 \
    --sample_times 20 --num_rollouts 5 \
    --eval_num 5 --save_num 5 \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_train

echo "Done: $(date)"
