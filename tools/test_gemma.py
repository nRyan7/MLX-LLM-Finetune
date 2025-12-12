"""
脚本名称: test_gemma.py
功能说明: 
这是一个交互式推理/聊天测试脚本。
用于加载微调后的 adapter 权重，与模型进行对话测试，以直观评估训练效果。
会自动检测当前目录下最新的 adapter 文件并加载。
"""
import sys
import mlx.core as mx
from mlx_lm import load, generate, stream_generate

def main():
    # Default inputs
    default_adapter = "adapters_gemma_27b_local_20251212_115447.npz"
    
    if len(sys.argv) > 1:
        adapter_path = sys.argv[1]
    else:
        # Try to find the latest adapter in the current directory if user didn't specify
        import glob
        import os
        adapters = sorted(glob.glob("../adapters_gemma_*.npz"), key=os.path.getmtime, reverse=True)
        if adapters:
            adapter_path = adapters[0]
            print(f"Found latest adapter: {adapter_path}")
        else:
            adapter_path = default_adapter

    # Auto-detect base model from adapter filename
    if "9b" in adapter_path.lower():
        model_name = "mlx-community/gemma-2-9b-it-4bit"
    elif "8bit" in adapter_path.lower():
        model_name = "mlx-community/gemma-2-27b-it-8bit"
    elif "local" in adapter_path.lower():
        model_name = "/Volumes/SSD/hf-cache/hub/gemma-2-27b-it-local-4bit"
    elif "27b" in adapter_path.lower():
        model_name = "mlx-community/gemma-2-27b-it-4bit" 
    else:
        print("Could not detect model from filename, defaulting to Gemma 2 27B 4-bit")
        model_name = "mlx-community/gemma-2-27b-it-4bit"

    print(f"Loading Base Model: {model_name}")
    print(f"Loading Adapter: {adapter_path}")
    
    try:
        model, tokenizer = load(model_name, adapter_path=adapter_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print("\n" + "="*50)
    print("Chat with Gemma (Type 'exit' or 'quit' to stop)")
    print("="*50 + "\n")

    chat_history = []

    while True:
        try:
            user_input = input("\033[1;32mUser:\033[0m ") # Green color for User
            if user_input.lower() in ["exit", "quit"]:
                break
            
            if not user_input.strip():
                continue

            # Append to history
            chat_history.append({"role": "user", "content": user_input})

            # Format prompt
            prompt = tokenizer.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=True)

            print("\033[1;34mModel:\033[0m ", end="", flush=True) # Blue color for Model

            # Generate
            # Streaming generation
            full_response = ""
            print(" ", end="", flush=True) # Space before output
            
            for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=512):
                token_str = response.text
                full_response += token_str
                print(token_str, end="", flush=True)
                
                # Check for stop token
                if "<end_of_turn>" in full_response:
                    # Clean up the output in history but we already printed it. 
                    # For a perfect CLI experience we might want to backspace but simply stopping is fine.
                    break
            
            print() # Newline
            
            # Clean up for history (remove the stop token if present)
            clean_response = full_response.split("<end_of_turn>")[0].strip()
            chat_history.append({"role": "model", "content": clean_response})
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
