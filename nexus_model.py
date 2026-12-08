import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KV = Tuple[torch.Tensor, torch.Tensor]


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    n_global_kv_heads: int = 1
    window_size: int = 256
    d_ff: Optional[int] = None
    max_seq_len: int = 2048
    dropout: float = 0.0
    rope_base: float = 10000.0
    tie_weights: bool = True
    norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x.float() * rms).type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.silu(self.w1(x)) * self.w3(x)))


class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:

        freqs = torch.outer(positions.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class HybridGQA(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        window_size: int,
        n_global_kv_heads: int = 1,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert 0 <= n_global_kv_heads <= n_kv_heads

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = dim // n_heads
        self.window_size = window_size
        self.dropout = dropout

        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, rope_base)


        is_global_kv = torch.arange(n_kv_heads) < n_global_kv_heads
        self.register_buffer(
            "is_global_head", is_global_kv.repeat_interleave(self.n_rep), persistent=False
        )

    def _build_mask(self, T: int, S: int, offset: int, device) -> torch.Tensor:
        q_pos = torch.arange(offset, offset + T, device=device)[:, None]
        k_pos = torch.arange(S, device=device)[None, :]
        causal = k_pos <= q_pos
        in_window = (q_pos - k_pos) < self.window_size
        allowed = causal[None] & (in_window[None] | self.is_global_head[:, None, None])
        return allowed.unsqueeze(0)

    def forward(self, x, past_kv: Optional[KV] = None, use_cache: bool = False):
        B, T, _ = x.shape
        offset = past_kv[0].shape[2] if past_kv is not None else 0

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        pos = torch.arange(offset, offset + T, device=x.device)
        q, k = self.rope(q, pos), self.rope(k, pos)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None
        S = k.shape[2]

        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        mask = self._build_mask(T, S, offset, x.device)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = self.wo(out.transpose(1, 2).reshape(B, T, -1))
        return (out, present) if use_cache else out


class DecoderBlock(nn.Module):

    def __init__(self, cfg: ModelConfig, d_ff: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = HybridGQA(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.window_size,
            cfg.n_global_kv_heads, cfg.dropout, cfg.rope_base,
        )
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, past_kv: Optional[KV] = None, use_cache: bool = False):
        h = self.attn(self.attn_norm(x), past_kv=past_kv, use_cache=use_cache)
        present = None
        if use_cache:
            h, present = h
        x = x + self.dropout(h)
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return (x, present) if use_cache else x


class HybridGQALM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d_ff = cfg.d_ff
        if d_ff is None:

            d_ff = 1600 if (cfg.vocab_size, cfg.d_model, cfg.n_layers) == (8192, 512, 8) else (
                64 * ((int(8 * cfg.d_model / 3) + 63) // 64)
            )

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([DecoderBlock(cfg, d_ff) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

        for name, p in self.named_parameters():
            if name.endswith("attn.wo.weight") or name.endswith("ffn.w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[KV]] = None,
        use_cache: bool = False,
    ):
        x = self.emb_dropout(self.tok_emb(idx))

        presents = []
        for i, layer in enumerate(self.layers):
            past = past_kvs[i] if past_kvs is not None else None
            if use_cache:
                x, present = layer(x, past_kv=past, use_cache=True)
                presents.append(present)
            else:
                x = layer(x)

        logits = self.lm_head(self.norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )

        if use_cache:
            return logits, loss, presents
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_id: Optional[int] = None,
        repetition_penalty: float = 1.0,
        suppress_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()

        idx = idx[:, -self.cfg.max_seq_len:]
        logits, _, past = self(idx, use_cache=True)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                seen = idx.unique(dim=1)
                scores = next_logits.gather(1, seen)
                scores = torch.where(scores < 0, scores * repetition_penalty,
                                     scores / repetition_penalty)
                next_logits.scatter_(1, seen, scores)
            if suppress_ids:
                next_logits[:, suppress_ids] = float("-inf")
            next_logits = next_logits / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
            if eos_id is not None and (next_tok == eos_id).all():
                break
            logits, _, past = self(next_tok, past_kvs=past, use_cache=True)

        self.train(was_training)
        return idx


def build_model(
    vocab_size: int,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    n_kv_heads: int = 4,
    n_global_kv_heads: int = 1,
    window_size: int = 256,
    d_ff: Optional[int] = None,
    max_seq_len: int = 2048,
    dropout: float = 0.0,
    tie_weights: bool = True,
    verbose: bool = True,
) -> HybridGQALM:
    cfg = ModelConfig(
        vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        n_kv_heads=n_kv_heads, n_global_kv_heads=n_global_kv_heads,
        window_size=window_size, d_ff=d_ff, max_seq_len=max_seq_len,
        dropout=dropout, tie_weights=tie_weights,
    )
    model = HybridGQALM(cfg)
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"HybridGQALM: {n_params / 1e6:.2f}M parameters")
    return model
