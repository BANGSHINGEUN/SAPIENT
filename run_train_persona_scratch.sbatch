#!/bin/bash
#SBATCH --job-name=train_persona_scratch
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_scratch_%j.out
#SBATCH --error=logs/train_persona_scratch_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1   # stream stdout live so dialog/progress show in .out

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# FROM SCRATCH: --load_rl_epoch 0 -> no checkpoint load -> random RL policy/Q init
# (GraphEncoder still uses the pretrained transe graph embeddings, same as baseline).
# Trains epochs 1..max_steps purely on the persona env.
# Saves to train-data-YELP_STAR-persona-scratch-epoch-N.tar  (distinct from the
# baseline epoch-100 and the post-trained -persona checkpoints -> no name collision).
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 0 --max_steps 60 \
    --sample_times 20 --num_rollouts 5 \
    --eval_num 5 --save_num 5 \
    --save_suffix=-persona-scratch \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_scratch

echo "Done: $(date)"
