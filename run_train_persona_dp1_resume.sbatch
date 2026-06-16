#!/bin/bash
#SBATCH --job-name=train_persona_dp1_res
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_dp1_resume_%j.out
#SBATCH --error=logs/train_persona_dp1_resume_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# RESUME the crashed post-training dp1 (dead-end -1.0) run from its last checkpoint
# (epoch 115). load==save filename (--save_suffix= empty) so it keeps appending to
# train-data-YELP_STAR-persona-dp1-epoch-N. Uses the malformed-id fix.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 115 --load_filename train-data-YELP_STAR-persona-dp1 --save_suffix= \
    --max_steps 150 \
    --sample_times 20 --num_rollouts 5 \
    --eval_num 5 --save_num 5 \
    --deadend_penalty=-1.0 \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_dp1

echo "Done: $(date)"
