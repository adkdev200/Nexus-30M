import argparse
import torch
from tokenizers import Tokenizer
from nexus_model import HybridGQALM, ModelConfig
PAD, EOS, USER, ASSIST = 0, 1, 2, 3

def get_device():
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = HybridGQALM(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    tokenizer = Tokenizer.from_str(checkpoint["tokenizer_json"])
    return model, tokenizer

@torch.inference_mode()
def reply(model, tokenizer, message, device, max_new_tokens=240, temperature=0.3, top_k=40):
    context = model.cfg.max_seq_len
    user_tokens = tokenizer.encode(message.replace("<|", "< |")).ids[:context // 2]
    prompt = [USER, *user_tokens, ASSIST]
    limit = max(1, min(max_new_tokens, context - len(prompt)))
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    output = model.generate(ids, limit, temperature=temperature, top_k=top_k, eos_id=EOS,
                           repetition_penalty=1.1, suppress_ids=[PAD, USER, ASSIST])
    generated = output[0, len(prompt):].tolist()
    if EOS in generated: generated = generated[:generated.index(EOS)]
    return tokenizer.decode(generated).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="nexus_work/nexus.pt")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_k", type=int, default=40)
    args = parser.parse_args()
    device = get_device()
    model, tokenizer = load_model(args.checkpoint, device)
    count = sum(p.numel() for p in model.parameters())
    print(f"Nexus | {count / 1e6:.2f}M parameters | {device}")
    def ask(text):
        print(reply(model, tokenizer, text, device, args.max_new_tokens,
                    args.temperature, args.top_k))
    if args.prompt is not None:
        ask(args.prompt)
        return
    print("Type a question; press Enter on an empty line to quit.")
    while True:
        try: question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt): break
        if not question: break
        print("Nexus>", end=" ")
        ask(question)
        print()

if __name__ == "__main__":
    main()
