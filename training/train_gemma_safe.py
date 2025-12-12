"""
脚本名称: train_gemma_safe.py
功能说明: 
这是一个带有安全监控机制的微调脚本。
除了执行常规的 LoRA 训练外，它还集成了 Loss 监控回调 (SafetyCallback)。
一旦在训练或验证过程中检测到 NaN (数值溢出) 错误，脚本会立即中断训练并记录错误日志，防止保存损坏的权重文件。
"""
import argparse
import sys
import os
import datetime
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.tuner.trainer import train, TrainingArgs, TrainingCallback
from mlx_lm.tuner.utils import linear_to_lora_layers
import mlx.optimizers as optim
from mlx_lm.lora import load_dataset 
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.utils import save_config

LOG_DIR = "../training_logs"
os.makedirs(LOG_DIR, exist_ok=True)

def log_error(step, message):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"error_log_{timestamp}.txt")
    with open(log_file, "a") as f:
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Step: {step}\n")
        f.write(f"Error: {message}\n")
        f.write("-" * 40 + "\n")
    print(f"\n[SAFETY] Error logged to {log_file}")

class SafetyCallback(TrainingCallback):
    def on_train_loss_report(self, train_info):
        loss = train_info.get('loss')
        step = train_info.get('iteration')
        if loss is not None and (mx.isnan(mx.array(loss)).item() or str(loss) == 'nan'):
             msg = f"NaN Loss detected at step {step}"
             log_error(step, msg)
             raise ValueError(msg)

    def on_val_loss_report(self, val_info):
        loss = val_info.get('val_loss')
        step = val_info.get('iteration')
        if loss is not None and (mx.isnan(mx.array(loss)).item() or str(loss) == 'nan'):
             msg = f"NaN Validation Loss at step {step}"
             log_error(step, msg)
             raise ValueError(msg)

def build_parser():
    parser = argparse.ArgumentParser(description="MLX LoRA Finetuning (Safe Mode)")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test", action="store_true")
    
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--adapter-path", type=str, default="adapters")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--grad-checkpoint", action="store_true")
    
    parser.add_argument("--val-batches", type=int, default=25)
    parser.add_argument("--steps-per-report", type=int, default=10)
    parser.add_argument("--steps-per-eval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    print(f"--- Loading Model: {args.model} ---")
    model, tokenizer = load(args.model)
    model.freeze()
    
    print(f"--- Applying LoRA (Layers: {args.num_layers}) ---")
    linear_to_lora_layers(model, args.num_layers, {"rank": 8, "scale": 20.0, "dropout": 0.05})

    print("--- Loading Datasets ---")
    train_set, valid_set, test_set = load_dataset(args, tokenizer)
    
    optimizer = optim.AdamW(learning_rate=args.learning_rate)
    
    # Ensure folder name usage
    os.makedirs(args.adapter_path, exist_ok=True)
    
    # Save training configuration
    print(f"Saving configuration to {args.adapter_path}")
    save_config(vars(args), os.path.join(args.adapter_path, "adapter_config.json"))

    adapter_file = os.path.join(args.adapter_path, "adapters.safetensors")

    training_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.save_every,
        adapter_file=adapter_file, 
        max_seq_length=args.max_seq_length,
        grad_checkpoint=args.grad_checkpoint
    )
    
    print("Starting training with Safety Callback...")
    try:
        train(
            model=model,
            args=training_args,
            optimizer=optimizer,
            train_dataset=CacheDataset(train_set),
            val_dataset=CacheDataset(valid_set),
            training_callback=SafetyCallback()
        )
    except ValueError as e:
        print(f"Training interrupted: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
