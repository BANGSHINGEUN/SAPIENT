#!/bin/bash
#SBATCH --job-name=train_persona_cache
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_cache_%j.out
#SBATCH --error=logs/train_persona_cache_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1   # stream stdout live so dialog/progress show in .out

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# Same post-training config as run_train_persona.sbatch BUT with --cache_decisions:
# the persona becomes a deterministic function of (persona, conversation, action),
# so an MCTS user's rollouts on the same path get the SAME reward -> reward
# differences reflect action quality (not LLM sampling noise) and the policy
# ranking objective gets a clean signal. Also skips duplicate API calls.
# Saves to train-data-YELP_STAR-persona-cache-epoch-N.tar; W&B run persona_cache.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 --max_steps 150 \
    --sample_times 20 --num_rollouts 5 \
    --eval_num 5 --save_num 5 \
    --save_suffix=-persona-cache \
    --cache_decisions \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_cache

echo "Done: $(date)"
