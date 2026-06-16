#!/bin/bash
#SBATCH --job-name=train_persona_nr20_scratch
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_nr20_scratch_%j.out
#SBATCH --error=logs/train_persona_nr20_scratch_%j.err

set -euo pipefail
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA
export PYTHONUNBUFFERED=1
cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"
python -c "import torch; print('torch.cuda.is_available:', torch.cuda.is_available())" || true

# From-scratch (random init, load_rl_epoch=0) persona training with the nr20 config:
# num_rollouts=20 + context-free decision caching. Separate filename + W&B run so it
# does not touch any existing job. Saves to train-data-YELP_STAR-persona-nr20-scratch.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 0 --max_steps 60 \
    --sample_times 60 --num_rollouts 20 --eval_num 5 --save_num 5 \
    --save_suffix=-persona-nr20-scratch --cache_decisions \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_nr20_scratch

echo "Done: $(date)"
