"""
脚本名称: step2_finetune_mlx.py
功能说明: 
这是基于 MLX 框架的核心微调脚本。
它负责加载 4-bit 量化的基础模型 (Base Model)，初始化 LoRA (Low-Rank Adaptation) 适配器，读取训练数据，并执行完整的训练循环。
支持定期保存 checkpoint、梯度累积、内存优化等功能，最终生成微调后的 Adapter 权重文件。
"""
import argparse
import sys
import os
from tqdm import tqdm
import mlx.optimizers as optim
import mlx.nn as nn
import mlx.core as mx
from mlx_lm import load
from mlx_lm.lora import linear_to_lora_layers, load_dataset, TrainingArgs
from mlx.utils import tree_flatten, tree_map

# 默认配置
DEFAULT_MODEL = "google/gemma-2-27b-it"
DEFAULT_DATA = "../mlx_data_gemma"
DEFAULT_ADAPTER_FILE = "adapters.npz"

def build_parser():
    parser = argparse.ArgumentParser(description="MLX LoRA Finetuning for Qwen")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Hugging Face model ID")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA, help="Path to data directory (containing train.jsonl, valid.jsonl)")
    parser.add_argument("--batch-size", type=int, default=1, help="Minibatch size")
    parser.add_argument("--lora-layers", type=int, default=16, help="Number of layers to fine-tune")
    parser.add_argument("--iters", type=int, default=1000, help="Training iterations")
    parser.add_argument("--val-batches", type=int, default=25, help="Number of validation batches")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Adam learning rate")
    parser.add_argument("--steps-per-report", type=int, default=10, help="Report loss every N steps")
    parser.add_argument("--steps-per-eval", type=int, default=200, help="Evaluate every N steps")
    parser.add_argument("--steps-per-save", type=int, default=1000, help="Save adapter every N steps")
    parser.add_argument("--adapter-file", type=str, default=DEFAULT_ADAPTER_FILE, help="Save adapter weights to this file")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--resume-adapter", type=str, default=None, help="Path to existing adapter weights to resume from")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm (default: 1.0)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    return parser

def save_adapters(model, base_filename, step=None, pbar=None):
    # 1. NaN Check
    trainable_params = tree_flatten(model.trainable_parameters())
    for k, v in trainable_params:
        if mx.isnan(v).any():
            msg = f"FATAL: NaN detected in layer {k} during save attempt!"
            if pbar:
                pbar.write(msg)
            else:
                print(msg)
            raise ValueError(msg)

    # 2. Determine Filename (Versioned)
    if step is not None:
        root, ext = os.path.splitext(base_filename)
        filename = f"{root}_step_{step}{ext}"
    else:
        filename = base_filename

    # 3. Log
    if pbar:
        pbar.write(f"Saving adapters to {filename}")
    else:
        tqdm.write(f"Saving adapters to {filename}")
    
    # 4. Save
    mx.savez(filename, **dict(trainable_params))


def main():
    parser = build_parser()
    args = parser.parse_args()

    print(f"--- Loading Model: {args.model} ---")
    model, tokenizer = load(args.model)

    print("--- Freezing base model parameters ---")
    model.freeze()

    print("--- Converting linear layers to LoRA ---")
    linear_to_lora_layers(
        model, 
        args.lora_layers, 
        {"rank": 8, "scale": 20.0, "dropout": 0.05}
    )

    if args.resume_adapter:
        print(f"--- Resuming from adapter: {args.resume_adapter} ---")
        model.load_weights(args.resume_adapter, strict=False)

    print("--- Trainable parameters ---")
    params = tree_flatten(model.trainable_parameters())
    p = 0
    for v in params:
        if hasattr(v, 'size'):
            p += v.size
        elif isinstance(v, tuple):
            for item in v:
                if hasattr(item, 'size'):
                    p += item.size

    print(f"{p / 10**6:.3f} M")

    print(f"--- Loading Datasets from {args.data} ---")
    # load_dataset expects an object with 'data' attribute (which args has)
    # Patch args to include train/test flags if missing
    if not hasattr(args, 'train'):
        args.train = True
    if not hasattr(args, 'test'):
        args.test = False
        
    train_set, valid_set, test_set = load_dataset(args, tokenizer)

    print(f"--- Starting Training ---")
    
    # Create TrainingArgs
    training_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.iters,
        adapter_file=args.adapter_file,
    )

    # Define optimizer
    optimizer = optim.AdamW(learning_rate=args.learning_rate)

    # Custom Training Loop
    print("--- Starting Custom Training Loop ---")
    
    # Ensure dataset is a list of arrays
    def ensure_list_of_arrays(dataset):
        print(f"DEBUG: Dataset type: {type(dataset)}")
        if len(dataset) > 0:
            print(f"DEBUG: First item type: {type(dataset[0])}")
            if isinstance(dataset[0], dict):
                print("Warning: Dataset contains dicts, tokenizing...")
                tokenized = []
                for item in dataset:
                    if 'text' in item:
                        tokens = tokenizer.encode(item['text'])
                        # Chunking logic with Overlap (Sliding Window)
                        # Overlap size: 1024 tokens (provides context for the next chunk)
                        overlap = 1024
                        stride = args.max_seq_length - overlap
                        if stride < 1: stride = 1 # Safety check
                        
                        for i in range(0, len(tokens), stride):
                            chunk = tokens[i : i + args.max_seq_length]
                            # Only keep chunks that are reasonably long (e.g. > 10 tokens) to avoid tiny tails
                            if len(chunk) > 10:
                                tokenized.append(mx.array(chunk))
                            # Stop if we've reached the end
                            if i + args.max_seq_length >= len(tokens):
                                break
                                
                    elif 'messages' in item:
                         text = tokenizer.apply_chat_template(item['messages'], tokenize=False)
                         tokens = tokenizer.encode(text)
                         # Chunking logic with Overlap
                         overlap = 1024
                         stride = args.max_seq_length - overlap
                         if stride < 1: stride = 1
                         
                         for i in range(0, len(tokens), stride):
                            chunk = tokens[i : i + args.max_seq_length]
                            if len(chunk) > 10:
                                tokenized.append(mx.array(chunk))
                            if i + args.max_seq_length >= len(tokens):
                                break
                                
                    elif 'prompt' in item and 'completion' in item:
                         # Handle prompt/completion format if needed, or just completion
                         text = item['prompt'] + item['completion']
                         tokens = tokenizer.encode(text)
                         # Chunking logic with Overlap
                         overlap = 1024
                         stride = args.max_seq_length - overlap
                         if stride < 1: stride = 1
                         
                         for i in range(0, len(tokens), stride):
                            chunk = tokens[i : i + args.max_seq_length]
                            if len(chunk) > 10:
                                tokenized.append(mx.array(chunk))
                            if i + args.max_seq_length >= len(tokens):
                                break
                    else:
                         print(f"Warning: Unknown item format: {item.keys()}")
                return tokenized
            elif isinstance(dataset[0], list):
                 return [mx.array(item) for item in dataset]
            elif isinstance(dataset[0], tuple):
                 return [mx.array(item[0]) if isinstance(item[0], list) else item[0] for item in dataset]
        return dataset

    train_set = ensure_list_of_arrays(train_set)
    valid_set = ensure_list_of_arrays(valid_set)
    
    print(f"Train set size: {len(train_set)}")
    if len(train_set) > 0:
        print(f"Sample 0 shape: {train_set[0].shape}")

    def loss_fn(model, X, mask=None):
        logits = model(X)
        targets = X[:, 1:]
        logits = logits[:, :-1, :]
        
        # Compute element-wise loss
        loss = nn.losses.cross_entropy(logits, targets, reduction='none')
        
        if mask is not None:
            # mask shape should match targets: (B, L-1)
            mask = mask[:, 1:]
            loss = loss * mask
            return loss.sum() / (mask.sum() + 1e-9) # Avoid div by zero
        else:
            return mx.mean(loss)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    # Training loop
    steps = args.iters
    batch_size = args.batch_size
    
    import numpy as np
    
    losses = []
    
    # Get pad token
    pad_token = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    
    # Progress bar
    pbar = tqdm(total=steps, desc="Training", ncols=100)

    for i in range(steps):
        # Sample batch
        idx = np.random.randint(0, len(train_set), batch_size)
        batch_items = [train_set[j] for j in idx]
        
        if batch_size == 1:
            batch = batch_items[0][None] # Add batch dim
            mask = None
        else:
            # Dynamic padding
            max_len = max(len(x) for x in batch_items)
            padded_batch = []
            batch_masks = []
            
            for item in batch_items:
                L = len(item)
                pad_len = max_len - L
                if pad_len > 0:
                    # Pad at end
                    padded = mx.concatenate([item, mx.full((pad_len,), pad_token, dtype=item.dtype)])
                    mask_i = mx.concatenate([mx.ones((L,)), mx.zeros((pad_len,))])
                else:
                    padded = item
                    mask_i = mx.ones((L,))
                
                padded_batch.append(padded)
                batch_masks.append(mask_i)
            
            batch = mx.stack(padded_batch)
            mask = mx.stack(batch_masks)
            
        loss, grads = loss_and_grad_fn(model, batch, mask)
        
        # Gradient Clipping
        if args.grad_clip > 0:
            # Flatten gradients to compute norm
            grad_flattened = [v.flatten() for _, v in tree_flatten(grads)]
            grad_concatenated = mx.concatenate(grad_flattened)
            norm = mx.linalg.norm(grad_concatenated)
            
            if norm > args.grad_clip:
                scale = args.grad_clip / (norm + 1e-6)
                grads = tree_map(lambda x: x * scale, grads)

        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
        
        losses.append(loss.item())
        
        # Explicitly delete variables to free graph
        del loss, grads, batch
        
        # Clear MLX cache
        mx.clear_cache()
        
        # Force Python GC periodically
        if (i + 1) % 10 == 0:
            import gc
            gc.collect()
        
        # Update progress bar
        pbar.set_postfix({"loss": f"{np.mean(losses[-10:]):.4f}"})
        pbar.update(1)

        if (i + 1) % args.steps_per_report == 0:
            # log to tqdm to avoid messing up the bar
            # tqdm.write(f"Step {i + 1}: Loss {np.mean(losses[-args.steps_per_report:]):.4f}")
            pass
            
        if (i + 1) % args.steps_per_save == 0:
            try:
                save_adapters(model, args.adapter_file, step=i+1, pbar=pbar)
            except ValueError:
                pbar.write("Training halted due to NaN detection.")
                break

    pbar.close()
    print(f"--- Training Complete ---")
    print(f"--- Training Complete ---")
    try:
        save_adapters(model, args.adapter_file, step=steps, pbar=None)
    except ValueError:
        print("Final save failed due to NaN.")

if __name__ == "__main__":
    main()
