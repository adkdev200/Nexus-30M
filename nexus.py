import argparse
from nexus_data import cmd_prep
from nexus_training import cmd_pretrain, cmd_sft
from inference import main as chat_main

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prep", "pretrain", "sft", "chat", "all"])
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--general_mb", type=float, default=200)
    parser.add_argument("--cyber_repeat", type=int, default=6)
    parser.add_argument("--sft_hf", default=None)
    parser.add_argument("--sft_q", default="question")
    parser.add_argument("--sft_a", default="answer")
    parser.add_argument("--pretrain_minutes", type=float, default=90)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_kv_heads", type=int, default=4)
    parser.add_argument("--n_global_kv_heads", type=int, default=2)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--eval_iters", type=int, default=30)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--sft_epochs", type=int, default=3)
    parser.add_argument("--sft_batch", type=int, default=8)
    parser.add_argument("--sft_lr", type=float, default=1e-4)
    parser.add_argument("--sft_dropout", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.command in ("prep", "all"): cmd_prep(args)
    if args.command in ("pretrain", "all"): cmd_pretrain(args)
    if args.command in ("sft", "all"): cmd_sft(args)
    if args.command == "chat":
        import sys
        sys.argv = [sys.argv[0]]
        chat_main()

if __name__ == "__main__":
    main()
