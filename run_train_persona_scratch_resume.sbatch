#!/bin/bash
#SBATCH --job-name=train_persona_scratch_res
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train_persona_scratch_resume_%j.out
#SBATCH --error=logs/train_persona_scratch_resume_%j.err

set -euo pipefail

source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA

export PYTHONUNBUFFERED=1

cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# RESUME the crashed scratch (-0.3) run from its last checkpoint (epoch 15).
# load==save filename (--save_suffix= empty) so it keeps appending to the same
# train-data-YELP_STAR-persona-scratch-epoch-N series. Uses the malformed-id fix.
python train_persona.py --data_name YELP_STAR --gpu 0 \
    --load_rl_epoch 15 --load_filename train-data-YELP_STAR-persona-scratch --save_suffix= \
    --max_steps 60 \
    --sample_times 20 --num_rollouts 5 \
    --eval_num 5 --save_num 5 \
    --llm_model gpt-5-nano --persona_eval_size 10 \
    --wandb --wandb_run_name persona_scratch

echo "Done: $(date)"
