
"""
脚本名称: check_data_integrity.py
功能说明: 
这是一个数据完整性检查工具。
用于扫描 JSONL 格式的训练数据文件，检查是否存在格式错误、缺字段 (messages, role, content) 或空内容。
同时也支持简单的 Tokenizer 模板验证，确保数据能被模型正确读取。
"""
import json
import mlx_lm
from mlx_lm import load

def check_file(filename, tokenizer=None):
    print(f"Checking {filename}...")
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"FATAL: Could not read file {filename}: {e}")
        return

    for i, line in enumerate(lines):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            print(f"Error: Line {i+1} is not valid JSON.")
            continue
        
        if "messages" not in item:
            print(f"Error: Line {i+1} missing 'messages' key.")
            continue
            
        messages = item["messages"]
        if not isinstance(messages, list):
             print(f"Error: Line {i+1} 'messages' is not a list.")
             continue
             
        for msg in messages:
            if "role" not in msg or "content" not in msg:
                print(f"Error: Line {i+1} message missing role or content.")
            
            if msg["role"] not in ["user", "model", "assistant", "system"]:
                 print(f"Warning: Line {i+1} unknown role '{msg['role']}'.")
            
            if not isinstance(msg["content"], str) or len(msg["content"].strip()) == 0:
                print(f"Error: Line {i+1} content is empty or not string.")

            # Check if tokenizer is happy
            if tokenizer:
                try:
                    txt = tokenizer.apply_chat_template(messages, tokenize=False)
                    if len(txt) == 0:
                         print(f"Error: Line {i+1} applies to empty string.")
                except Exception as e:
                    print(f"Error: Line {i+1} failed chat template: {e}")

    print(f"Finished checking {len(lines)} lines in {filename}.")

if __name__ == "__main__":
    # Optional: Load tokenizer to check templates, but just JSON check is a good start
    # tokenizer = load("mlx-community/gemma-2-27b-it-4bit")[1] 
    check_file("mlx_data_gemma/train.jsonl")
    check_file("mlx_data_gemma/valid.jsonl")
