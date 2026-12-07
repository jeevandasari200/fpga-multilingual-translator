"""
Train TinyTransformer on English -> Hindi parallel corpus.
Includes optional Weight/Activation Fake-Quantization (QAT) fine-tuning.
"""

import argparse
from pathlib import Path
import math
import sentencepiece as spm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import ModelConfig, TinyTransformer, count_parameters


class ParallelTextDataset(Dataset):
    def __init__(self, en_path: Path, hi_path: Path, sp: spm.SentencePieceProcessor, max_len: int, lang_tag: str = "<hi>"):
        self.sp = sp
        self.max_len = max_len
        self.lang_id = sp.piece_to_id(lang_tag)
        self.bos_id = sp.bos_id()
        self.eos_id = sp.eos_id()
        self.pad_id = sp.pad_id()

        with open(en_path, "r", encoding="utf-8") as fe, open(hi_path, "r", encoding="utf-8") as fh:
            self.pairs = [(e.strip(), h.strip()) for e, h in zip(fe, fh) if e.strip() and h.strip()]

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode_pad(self, ids: list[int]) -> torch.Tensor:
        ids = ids[: self.max_len]
        if len(ids) < self.max_len:
            ids = ids + [self.pad_id] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        en, hi = self.pairs[idx]
        # Prefix source with target language tag so Telugu/Tamil can share the model later
        src = [self.lang_id] + self.sp.encode(en, out_type=int)[: self.max_len - 2] + [self.eos_id]
        tgt_tokens = self.sp.encode(hi, out_type=int)[: self.max_len - 2]
        tgt_in = [self.bos_id] + tgt_tokens
        tgt_out = tgt_tokens + [self.eos_id]
        return self._encode_pad(src), self._encode_pad(tgt_in), self._encode_pad(tgt_out)


@torch.no_grad()
def evaluate(model: TinyTransformer, loader: DataLoader, sp: spm.SentencePieceProcessor, device: torch.device) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=model.cfg.pad_id)
    total_loss = 0.0
    hyps, refs = [], []

    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        logits = model(src, tgt_in)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
        total_loss += loss.item()

        if len(hyps) < 200:
            pred = model.greedy_decode(src, max_len=model.cfg.max_seq_len)
            for p, r in zip(pred.tolist(), tgt_out.tolist()):
                p_clean = [t for t in p if t not in (sp.pad_id(), sp.bos_id(), sp.eos_id())]
                r_clean = [t for t in r if t not in (sp.pad_id(), sp.bos_id(), sp.eos_id())]
                hyps.append(sp.decode(p_clean))
                refs.append(sp.decode(r_clean))

    avg_loss = total_loss / max(1, len(loader))
    chrf = 0.0
    try:
        import sacrebleu
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    except Exception:
        pass
    return avg_loss, chrf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--spm-model", type=Path, default=Path("data/spm_en_hi.model"))
    ap.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/tiny_en_hi.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sp = spm.SentencePieceProcessor(model_file=str(args.spm_model))
    cfg = ModelConfig(vocab_size=sp.vocab_size())
    model = TinyTransformer(cfg).to(device)
    print(f"Training TinyTransformer ({count_parameters(model):,} params) on {device}")

    train_ds = ParallelTextDataset(args.data_dir / "train.en", args.data_dir / "train.hi", sp, cfg.max_seq_len)
    val_ds = ParallelTextDataset(args.data_dir / "valid.en", args.data_dir / "valid.hi", sp, cfg.max_len if hasattr(cfg, "max_len") else cfg.max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id, label_smoothing=0.1)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for src, tgt_in, tgt_out in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt_in)
            loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()

        val_loss, val_chrf = evaluate(model, val_loader, sp, device)
        print(f"Epoch {epoch:02d} | train_loss={running/max(1,len(train_loader)):.4f} | val_loss={val_loss:.4f} | val_chrF={val_chrf:.2f}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, args.out_ckpt)
            print(f"  -> Saved best checkpoint to {args.out_ckpt}")


if __name__ == "__main__":
    main()
