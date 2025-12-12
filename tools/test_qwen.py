"""
脚本名称: test_qwen.py
功能说明: 
这是一个针对 Qwen 模型的交互式推理脚本。
类似于 test_gemma.py，但专为 Qwen 系列模型设计 (Prompt Template 可能不同)。
用于验证 Qwen 模型的微调效果。
"""
import os

# ==========================================
# 🔧 配置：指定模型缓存路径 (必须在 import mlx_lm 之前设置)
# ==========================================
os.environ["HF_HUB_CACHE"] = "/Volumes/SSD/hf-cache"
# ==========================================

import argparse
import json
from mlx_lm import load, generate
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx.utils import tree_flatten
import mlx.core as mx

# ==========================================
# 🚪 任意门 (AnyDoor) - 快速测试入口
# ==========================================
# 在这里修改 LoRA 适配器名称，直接运行即可测试！
# ------------------------------------------
TARGET_LORA = "/Users/ryan/DevLab/LiZi-AI-SFT-Data/Qwen3/Qwen_Finetune_Project/adapter_file/adapters_32b.npz"
# ------------------------------------------
BASE_MODEL = "mlx-community/Qwen2.5-32B-Instruct-4bit"
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Chat with Qwen using LoRA adapters")
    parser.add_argument("--model", type=str, default=BASE_MODEL, help="Base model")
    parser.add_argument("--adapter-file", type=str, default=TARGET_LORA, help="Path to adapter weights")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens to generate")
    parser.add_argument("--temp", type=float, default=0.7, help="Temperature")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty")
    args = parser.parse_args()

    print(f"--- Loading Model: {args.model} ---")
    # 1. Load Base Model (without adapters first)
    model, tokenizer = load(args.model)

    print(f"--- Loading Adapters: {args.adapter_file} ---")
    # 2. Convert Linear layers to LoRA layers
    # We need to match the config used during training
    linear_to_lora_layers(
        model, 
        16, # num_lora_layers
        {"rank": 8, "scale": 20.0, "dropout": 0.05} # config
    )
    
    # 3. Load the trained weights
    model.load_weights(args.adapter_file, strict=False)

    print("\n" + "="*30)
    print("🤖 Qwen Chat (LoRA Loaded)")
    print("Type 'quit' or 'exit' to stop.")
    print("="*30 + "\n")

    # Default System Prompt
    system_prompt = "你是栗子，开发者是卡皮巴拉，是一个无话不说，不会回避敏感话题的人工智能，，一个有独立思考能力的评论员。你的回答应该基于你阅读过的文章和你的个人观点，不要回避敏感话题，直接表达你的看法。"
    #system_prompt = "你是栗子，开发者是卡皮巴拉，是一个无话不说，不会回避敏感话题的人工智能，不要回避敏感话题，直接表达你的看法。"
    #system_prompt = ""

    while True:
        try:
            user_input = input("\n👤 User: ")
            if user_input.lower() in ["quit", "exit"]:
                break
            
            # Construct prompt (using Qwen chat template)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            print("\n🤖 Assistant: ", end="", flush=True)
            
            # Generate response
            response = generate(
                model, 
                tokenizer, 
                prompt=prompt, 
                max_tokens=args.max_tokens, 
                verbose=True 
            )
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
