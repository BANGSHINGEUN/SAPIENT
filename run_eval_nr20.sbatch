#!/bin/bash
#SBATCH --job-name=eval_nr20
#SBATCH --partition=P2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_nr20_%j.out
#SBATCH --error=logs/eval_nr20_%j.err

set -euo pipefail
source /home/s2/shingeunbang/anaconda3/etc/profile.d/conda.sh
conda activate SA
export PYTHONUNBUFFERED=1
cd /home/s2/shingeunbang/SAPIENT

echo "Node: $(hostname)  GPU: $CUDA_VISIBLE_DEVICES  Start: $(date)"
nvidia-smi || echo "WARN: nvidia-smi found no devices on $(hostname)"

# Persona eval (100 held-out test tuples) of the nr20 post-trained checkpoint (epoch 130).
python evaluate_persona.py --data_name YELP_STAR --gpu 0 \
    --load_filename train-data-YELP_STAR-persona-nr20 --load_rl_epoch 130 \
    --user_split --persona_eval_size 100 --persona_verbose_num 10 \
    --cache_decisions --llm_model gpt-5-nano \
    --wandb --wandb_run_name eval_nr20_ep130

echo "Done: $(date)"
