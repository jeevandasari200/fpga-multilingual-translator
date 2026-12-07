"""
Tiny Encoder-Decoder Transformer for English -> Indian Language Translation.
Designed for Nexys A7-100T FPGA (int8 weights, int32 accumulators, power-of-2 shifts).

Key hardware-friendly choices:
- Pre-LN RMSNorm (no mean subtraction, rsqrt LUT in hardware)
- ReLU in FFN (zero-cost clamp in hardware)
- Weight-tied src/tgt embeddings and LM head
- All matrix dimensions are multiples of 8 for an 8x8 systolic array
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 160
    n_heads: int = 4
    d_ff: int = 384
    n_enc_layers: int = 3
    n_dec_layers: int = 3
    max_seq_len: int = 32
    dropout: float = 0.1
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.d_model = cfg.d_model

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, _ = q_in.shape
        Lk = k_in.shape[1]

        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(k_in).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(v_in).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float("-inf"))

        probs = F.softmax(scores, dim=-1)
        probs = self.dropout(probs)
        ctx = torch.matmul(probs, v)
        ctx = ctx.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        return self.o_proj(ctx)


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=True)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(F.relu(self.w1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, src_pad_mask: torch.Tensor | None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, src_pad_mask))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = MultiHeadAttention(cfg)
        self.norm3 = RMSNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        tgt_mask: torch.Tensor | None,
        src_pad_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, tgt_mask))
        h = self.norm2(x)
        x = x + self.dropout(self.cross_attn(h, enc_out, enc_out, src_pad_mask))
        x = x + self.dropout(self.ffn(self.norm3(x)))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

        self.enc_layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_enc_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_dec_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        # Weight-tied LM head
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device).unsqueeze(0).expand(B, L)
        return self.dropout(self.tok_emb(ids) + self.pos_emb(pos))

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # True where token is PAD (masked out)
        src_pad_mask = (src_ids == self.cfg.pad_id).unsqueeze(1).unsqueeze(2)
        x = self._embed(src_ids)
        for layer in self.enc_layers:
            x = layer(x, src_pad_mask)
        return x, src_pad_mask

    def decode(
        self,
        tgt_ids: torch.Tensor,
        enc_out: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, Lt = tgt_ids.shape
        causal = torch.triu(
            torch.ones((Lt, Lt), dtype=torch.bool, device=tgt_ids.device), diagonal=1
        ).unsqueeze(0).unsqueeze(0)
        tgt_pad = (tgt_ids == self.cfg.pad_id).unsqueeze(1).unsqueeze(2)
        tgt_mask = causal | tgt_pad

        x = self._embed(tgt_ids)
        for layer in self.dec_layers:
            x = layer(x, enc_out, tgt_mask, src_pad_mask)
        x = self.final_norm(x)
        return self.lm_head(x)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        enc_out, src_pad_mask = self.encode(src_ids)
        return self.decode(tgt_ids, enc_out, src_pad_mask)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
        self.eval()
        max_len = max_len or self.cfg.max_seq_len
        B = src_ids.shape[0]
        enc_out, src_pad_mask = self.encode(src_ids)
        ys = torch.full((B, 1), self.cfg.bos_id, dtype=torch.long, device=src_ids.device)
        for _ in range(max_len - 1):
            logits = self.decode(ys, enc_out, src_pad_mask)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_tok], dim=1)
            if (next_tok == self.cfg.eos_id).all():
                break
        return ys


def count_parameters(model: nn.Module) -> int:
    # Unique parameters (respects weight tying)
    return sum(p.numel() for p in set(model.parameters()))


if __name__ == "__main__":
    cfg = ModelConfig()
    m = TinyTransformer(cfg)
    print(f"Unique parameters: {count_parameters(m):,}")
