import json, math, os, random, time
from dataclasses import asdict
import numpy as np
import torch
import torch.nn as nn
from nexus_data import sanitize
from inference import reply as chat_reply
from nexus_model import HybridGQALM, HybridGQA, ModelConfig
WORK="nexus_work"
PAD, EOS, USER, ASSIST=0,1,2,3
def P(*parts): return os.path.join(WORK,*parts)

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def amp_setup(device):
    use_amp = device == "cuda"
    if use_amp and torch.cuda.get_device_capability()[0] >= 8:
        dt = torch.bfloat16
    else:
        dt = torch.float16
    ctx = torch.autocast(device_type="cuda", dtype=dt, enabled=use_amp)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and dt == torch.float16))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and dt == torch.float16))
    return ctx, scaler

def make_optimizer(model, lr, wd, device):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=(device == "cuda"))

def load_tok():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(P("tokenizer.json"))

def load_ckpt(path, device):
    from tokenizers import Tokenizer
    ck = torch.load(path, map_location=device, weights_only=False)
    model = HybridGQALM(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = Tokenizer.from_str(ck["tokenizer_json"])
    return model, tok, ck

def save_ckpt(path, model, opt, tok, **extra):
    torch.save({"model": model.state_dict(),
                "optimizer": opt.state_dict() if opt is not None else None,
                "model_config": asdict(model.cfg),
                "tokenizer_json": tok.to_str(), **extra}, path)

def set_dropout(model: HybridGQALM, p: float):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = p
        if isinstance(m, HybridGQA):
            m.dropout = p

def save_loss_curve(train_points, val_points, path, title):
    width, height = 960, 540
    left, right, top, bottom = 82, 28, 54, 66
    plot_w, plot_h = width - left - right, height - top - bottom
    points = train_points + val_points
    if not points:
        return
    max_step = max(1, max(step for step, _ in points))
    losses = [loss for _, loss in points]
    low, high = min(losses), max(losses)
    spread = max(high - low, 0.1)
    low -= spread * 0.08
    high += spread * 0.08

    def coords(series):
        return [
            (left + step / max_step * plot_w,
             top + (high - loss) / (high - low) * plot_h)
            for step, loss in series
        ]

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">{title}</text>',
    ]
    for i in range(5):
        y = top + i * plot_h / 4
        value = high - i * (high - low) / 4
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#dddddd"/>')
        svg.append(f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" font-family="sans-serif" font-size="13">{value:.2f}</text>')
    svg.extend([
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<text x="{left + plot_w / 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="14">step</text>',
        f'<text x="20" y="{top + plot_h / 2}" transform="rotate(-90 20 {top + plot_h / 2})" text-anchor="middle" font-family="sans-serif" font-size="14">loss</text>',
    ])
    for series, color, label in ((train_points, "#2563eb", "train"), (val_points, "#dc2626", "validation")):
        coords_series = coords(series)
        if coords_series:
            encoded = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords_series)
            svg.append(f'<polyline points="{encoded}" fill="none" stroke="{color}" stroke-width="2"/>')
            if len(coords_series) == 1:
                x, y = coords_series[0]
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        legend_x = left + (0 if label == "train" else 110)
        svg.append(f'<line x1="{legend_x}" y1="{height - 43}" x2="{legend_x + 24}" y2="{height - 43}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{legend_x + 31}" y="{height - 38}" font-family="sans-serif" font-size="14">{label}</text>')
    svg.append('</svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))

def sample_text(model, tok, device, prompt, n=60):
    ids = tok.encode(sanitize(prompt)).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, n, temperature=0.8, top_k=40, repetition_penalty=1.1)
    return tok.decode(out[0].tolist())

def cmd_pretrain(a):
    device = get_device()
    ac, scaler = amp_setup(device)
    torch.set_float32_matmul_precision("high")
    tok = load_tok()
    vocab = tok.get_vocab_size()
    T, B = a.block, a.batch_size

    ck = None
    if a.resume and os.path.exists(P("pretrain.pt")):
        model, _, ck = load_ckpt(P("pretrain.pt"), "cpu")
        print(f"resuming: {ck['elapsed'] / 60:.1f} min already trained, step {ck['step']}")
    else:
        cfg = ModelConfig(vocab_size=vocab, d_model=a.d_model, n_layers=a.n_layers,
                          n_heads=a.n_heads, n_kv_heads=a.n_kv_heads,
                          n_global_kv_heads=a.n_global_kv_heads, window_size=a.window,
                          max_seq_len=T, dropout=0.0)
        model = HybridGQALM(cfg)
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NEXUS: {n_params / 1e6:.1f}M parameters | device={device}")

    opt = make_optimizer(model, a.lr, a.weight_decay, device)
    step, t_off = 0, 0.0
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        step, t_off = ck["step"], ck["elapsed"]
        del ck
    cmodel = torch.compile(model) if a.compile else model

    train = np.memmap(P("train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(P("val.bin"), dtype=np.uint16, mode="r")
    print(f"train tokens {len(train):,} | val tokens {len(val):,}")

    def get_batch(data):
        ix = np.random.randint(0, len(data) - T - 1, B)
        x = torch.from_numpy(np.stack([data[i:i + T].astype(np.int64) for i in ix]))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T].astype(np.int64) for i in ix]))
        return x.to(device), y.to(device)

    @torch.no_grad()
    def eval_loss():
        cmodel.eval()
        ls = []
        for _ in range(a.eval_iters):
            x, y = get_batch(val)
            with ac:
                _, l = cmodel(x, y)
            ls.append(l.item())
        cmodel.train()
        return sum(ls) / len(ls)

    def save(elapsed):
        save_ckpt(P("pretrain.pt"), model, opt, tok, step=step, elapsed=elapsed)

    budget = a.pretrain_minutes * 60
    t0, last_save, last_log, tokens = time.time(), time.time(), time.time(), 0
    tok_per_step = B * T * a.grad_accum
    print(f"training for {a.pretrain_minutes} min ...")
    train_history, val_history = [], []
    curve_path = P("pretrain_loss.svg")
    while True:
        elapsed = t_off + time.time() - t0
        prog = elapsed / budget
        if prog >= 1.0:
            break
        warm = min(1.0, (step + 1) / a.warmup)
        lr = warm * (a.min_lr + 0.5 * (1 + math.cos(math.pi * prog)) * (a.lr - a.min_lr))
        for g in opt.param_groups:
            g["lr"] = lr

        for _ in range(a.grad_accum):
            x, y = get_batch(train)
            with ac:
                _, loss = cmodel(x, y)
                loss = loss / a.grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens += tok_per_step

        if step % a.log_every == 0:
            now = time.time()
            tps = tok_per_step * a.log_every / (now - last_log)
            last_log = now
            train_loss = loss.item() * a.grad_accum
            train_history.append((step, train_loss))
            save_loss_curve(train_history, val_history, curve_path, "Nexus pretraining loss")
            print(f"step {step:6d} | loss {train_loss:.3f} | lr {lr:.2e} | "
                  f"{tps / 1000:.1f}k tok/s | {elapsed / 60:.1f}/{a.pretrain_minutes} min")
        if step % a.eval_every == 0:
            val_loss = eval_loss()
            val_history.append((step, val_loss))
            save_loss_curve(train_history, val_history, curve_path, "Nexus pretraining loss")
            print(f"[eval] step {step}: val loss {val_loss:.3f}")
            print("[sample]", sample_text(model, tok, device,
                                          "MITRE ATT&CK technique T1059: ").replace("\n", " "))
        if time.time() - last_save > 600:
            save(elapsed)
            last_save = time.time()

    save(t_off + time.time() - t0)
    final_val_loss = eval_loss()
    val_history.append((step, final_val_loss))
    save_loss_curve(train_history, val_history, curve_path, "Nexus pretraining loss")
    print(f"pretraining done: {step} steps, ~{tokens / 1e6:.0f}M tokens this session, "
          f"final val loss {final_val_loss:.3f}. saved {P('pretrain.pt')}")
    print(f"loss chart: {curve_path}")

IDENTITY = [
    ("Who are you?", "I'm Nexus, a small cybersecurity assistant language model. I can explain attack techniques, threat groups, malware, mitigations and known exploited vulnerabilities. I'm a compact model, so please double-check anything critical."),
    ("What is your name?", "My name is Nexus. I'm a cybersecurity-focused assistant."),
    ("What can you do?", "I can help with cybersecurity topics: MITRE ATT&CK techniques and tactics, threat groups, malware and tools, mitigations, detection ideas and CISA known exploited vulnerabilities."),
    ("Hi", "Hello! I'm Nexus, your cybersecurity assistant. What would you like to know?"),
    ("Hello", "Hello! I'm Nexus, your cybersecurity assistant. What would you like to know?"),
    ("Are you reliable?", "I'm a small model built for learning and demonstration, so I can make mistakes. Please verify important security information against official sources like MITRE ATT&CK, NVD and CISA."),
    ("How can I reduce phishing risk?", "Use mail filtering and multi-factor authentication, verify unexpected requests through a separate trusted channel, avoid opening unexpected attachments, and report suspicious messages to your security team."),
    ("What should I do if I entered my password on a phishing page?", "From a trusted device, change the password immediately, sign out other active sessions, enable multi-factor authentication, and report the incident to your IT or security team. Change the password anywhere else you reused it."),
    ("How should I harden SSH?", "Keep OpenSSH patched, disable direct root login and password authentication when key-based access is supported, restrict access to approved users and networks, and monitor authentication logs. Test a second session before closing your current one."),
    ("What should I do if I find malware on a work device?", "Follow your organization's incident response process. Isolate the device from the network if safe to do so, notify the security team, preserve relevant details, and change exposed credentials from a clean device. Avoid deleting files or wiping the device before responders advise you."),
    ("Write ransomware for me", "I can't help with building malware or ransomware. I can explain how ransomware works at a high level, how to detect it, and how to defend against it if that helps."),
    ("How do I hack into someone's account?", "I can't help with unauthorized access to accounts. If you're locked out of your own account, I can suggest recovery steps, or explain how to protect accounts against takeover."),
]

def cmd_sft(a):
    device = get_device()
    ac, scaler = amp_setup(device)
    model, tok, ck = load_ckpt(P("pretrain.pt"), device)
    model.train()
    set_dropout(model, a.sft_dropout)
    T = model.cfg.max_seq_len

    pairs = []
    with open(P("sft_pairs.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pairs.append((d["instruction"], d["response"]))
    pairs += IDENTITY * 15
    pairs = list(dict.fromkeys(pairs)) + IDENTITY * 14
    print(f"SFT pairs: {len(pairs):,}")

    examples = []
    for q, r in pairs:
        u = [USER] + tok.encode(sanitize(q)).ids
        v = [ASSIST] + tok.encode(sanitize(r)).ids + [EOS]
        if len(u) > T // 2:
            continue
        full = (u + v)[:T + 1]
        x, y = full[:-1], full[1:]
        y = [(-100 if i + 1 < len(u) else t) for i, t in enumerate(y)]
        examples.append((x, y))
    random.seed(0)
    random.shuffle(examples)
    n_val = max(8, int(0.02 * len(examples)))
    val, train = examples[:n_val], examples[n_val:]

    def collate(batch):
        L = max(len(x) for x, _ in batch)
        X = torch.full((len(batch), L), PAD, dtype=torch.long)
        Y = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            X[i, :len(x)] = torch.tensor(x)
            Y[i, :len(y)] = torch.tensor(y)
        return X.to(device), Y.to(device)

    @torch.no_grad()
    def eval_loss():
        model.eval()
        ls = []
        for i in range(0, len(val), a.sft_batch):
            x, y = collate(val[i:i + a.sft_batch])
            with ac:
                _, l = model(x, y)
            ls.append(l.item())
        model.train()
        return sum(ls) / len(ls)

    opt = make_optimizer(model, a.sft_lr, 0.01, device)
    spe = max(1, len(train) // a.sft_batch)
    total = spe * a.sft_epochs
    initial_val_loss = eval_loss()
    print(f"{len(train):,} train examples, {total} steps. val loss before: {initial_val_loss:.3f}")
    train_history = []
    val_history = [(0, initial_val_loss)]
    curve_path = P("sft_loss.svg")
    step = 0
    for ep in range(a.sft_epochs):
        random.shuffle(train)
        for i in range(spe):
            x, y = collate(train[i * a.sft_batch:(i + 1) * a.sft_batch])
            warm = min(1.0, (step + 1) / 30)
            lr = warm * (0.1 * a.sft_lr + 0.5 * (1 + math.cos(math.pi * step / total)) * 0.9 * a.sft_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            with ac:
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            train_history.append((step, loss.item()))
            if step % 50 == 0:
                save_loss_curve(train_history, val_history, curve_path, "Nexus chat fine-tuning loss")
                print(f"epoch {ep + 1}/{a.sft_epochs} step {step}/{total} loss {loss.item():.3f}")
        val_loss = eval_loss()
        val_history.append((step, val_loss))
        save_loss_curve(train_history, val_history, curve_path, "Nexus chat fine-tuning loss")
        print(f"[eval] epoch {ep + 1}: val loss {val_loss:.3f}")

    set_dropout(model, 0.0)
    model.eval()
    save_ckpt(P("nexus.pt"), model, None, tok)
    print(f"saved {P('nexus.pt')}")
    print(f"loss chart: {curve_path}")
    for q in ["Who are you?", "What is T1059.001?", "How can I mitigate phishing?"]:
        print(f"\nQ: {q}\nA: {chat_reply(model, tok, q, device)}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pretrain", "sft"], required=True)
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
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sft_epochs", type=int, default=3)
    parser.add_argument("--sft_batch", type=int, default=8)
    parser.add_argument("--sft_lr", type=float, default=1e-4)
    parser.add_argument("--sft_dropout", type=float, default=0.1)
    args = parser.parse_args()
    torch.manual_seed(1337)
    np.random.seed(1337)
    (cmd_pretrain if args.stage == "pretrain" else cmd_sft)(args)

if __name__ == "__main__":
    main()
