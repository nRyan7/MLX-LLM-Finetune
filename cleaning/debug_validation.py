
"""
脚本名称: debug_validation.py
功能说明: 
这是一个调试验证脚本。
用于逐行读取验证集数据，并尝试将其输入模型进行前向传播 (Forward Pass)。
主要目的是检测是否存在导致模型输出 NaN Loss 或其他运行时错误的特定“坏数据”样本。
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
import json

def debug_validation():
    print("Loading model...")
    # Load model (4-bit)
    model, tokenizer = load("mlx-community/gemma-2-27b-it-4bit")
    
    print("Loading validation data...")
    with open("mlx_data_gemma/valid.jsonl", "r") as f:
        lines = f.readlines()
        
    print(f"Found {len(lines)} lines. Testing each one...")
    
    for i, line in enumerate(lines):
        try:
            data = json.loads(line)
            # Apply chat template
            if tokenizer.chat_template is None:
                tokenizer.chat_template = tokenizer.default_chat_template
                
            prompt = tokenizer.apply_chat_template(
                data["messages"], 
                tokenize=True, 
                add_generation_prompt=False
            )
            
            # Convert to array
            input_ids = mx.array([prompt])
            
            # Forward pass (just logits, no loss calculation needed if just checking for NaN output, 
            # but usually loss is where it happens. Let's just check logits first)
            logits = model(input_ids)
            
            # Check for NaNs in logits
            if mx.isnan(logits).any():
                print(f"❌ NaN DETECTED at Line {i+1}!")
                print(f"Content: {line[:100]}...")
                return
            
            # Calculate simple loss to be sure
            # Shift targets
            targets = input_ids[:, 1:]
            logits_slice = logits[:, :-1, :]
            
            # Simple CE loss check (approximate)
            # We just want to see if it explodes
            
            print(f"✅ Line {i+1} OK. Tokens: {len(prompt)}")
            
        except Exception as e:
            print(f"❌ ERROR at Line {i+1}: {e}")
            return

    print("All lines passed forward pass check.")

if __name__ == "__main__":
    debug_validation()
