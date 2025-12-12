
"""
脚本名称: sanity_check.py
功能说明: 
这是一个快速健康检查脚本。
用于在训练前或训练后，使用最基本的输入 ("Hello", "你好") 测试模型是否能够正常推理。
如果模型输出全部为 NaN 或崩溃，则说明模型权重或环境存在严重问题。
"""
import mlx.core as mx
from mlx_lm import load

def sanity_check():
    print("Loading model...")
    model, tokenizer = load("/Volumes/SSD/hf-cache/hub/gemma-2-27b-it-local-4bit")
    
    prompts = ["Hello", "你好", "Test"]
    
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.encode(text)
        input_ids = mx.array([tokens])
        
        logits = model(input_ids)
        if mx.isnan(logits).any():
            print(f"❌ NaN for '{p}'")
        else:
            print(f"✅ OK for '{p}'")

if __name__ == "__main__":
    sanity_check()
