#!/bin/bash
#SBATCH --job-name=train_persona_dp1
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_dp1_%j.out
#SBATCH --error=logs/train_persona_dp1_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1   # stream stdout live so dialog/progress show in .out

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# Same post-training config as run_train_persona.sbatch BUT with a stronger dead-end
# penalty (-1.0 instead of the default until_T=-0.3). Saves to a separate filename
# (train-data-YELP_STAR-persona-dp1-epoch-N.tar) and W&B run for A/B comparison.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 100 --max_steps 150 \
    --sample_times 20 --num_rollouts 5 \
    --eval_num 5 --save_num 5 \
    --save_suffix=-persona-dp1 \
    --deadend_penalty=-1.0 \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_dp1

echo "Done: $(date)"
