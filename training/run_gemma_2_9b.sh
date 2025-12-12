#!/bin/bash

# 脚本名称: run_gemma_2_9b.sh
# 功能说明: 
# 这是一个特定模型 (Gemma 2 9B) 的训练启动脚本。
# 针对较小的 9B 参数版本，配置了适合其显存占用的训练参数 (如较大的 batch size)。
# 适用于快速迭代实验或资源受限环境下的微调任务。

# Force use of the correct token
# export HF_TOKEN="your_token_here"

echo "Starting Gemma 2 9B Fine-tuning..."

# Generate timestamped filename
timestamp=$(date +%Y%m%d_%H%M%S)
adapter_file="adapters_gemma_9b_${timestamp}.npz"

python -m mlx_lm lora \
    --model mlx-community/gemma-2-9b-it-4bit \
    --train \
    --grad-checkpoint \
    --data ../mlx_data_gemma \
    --batch-size 4 \
    --num-layers 16 \
    --iters 1200 \
    --learning-rate 1e-5 \
    --max-seq-length 4096 \
    --save-every 200 \
    --adapter-path "../${adapter_file}"
