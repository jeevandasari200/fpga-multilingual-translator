"""
Prepare parallel English-Hindi dataset and train a shared 4096-token SentencePiece model.
Supports:
  1. HuggingFace `cfilt/iitb-english-hindi` (default)
  2. Local TSV file (--tsv path/to/en_hi.tsv)
  3. Built-in mini demo corpus (--demo, useful for quick pipeline testing)
"""

import argparse
from pathlib import Path
import random
import sentencepiece as spm

DEMO_PAIRS = [
    ("Hello, how are you?", "नमस्ते, आप कैसे हैं?"),
    ("I am fine, thank you.", "मैं ठीक हूँ, धन्यवाद।"),
    ("What is your name?", "आपका नाम क्या है?"),
    ("My name is Raj.", "मेरा नाम राज है।"),
    ("Where do you live?", "आप कहाँ रहते हैं?"),
    ("I live in India.", "मैं भारत में रहता हूँ।"),
    ("Good morning.", "सुप्रभात।"),
    ("Good night.", "शुभ रात्रि।"),
    ("Please help me.", "कृपया मेरी मदद करें।"),
    ("Thank you very much.", "आपका बहुत धन्यवाद।"),
    ("I love learning new things.", "मुझे नई चीजें सीखना पसंद है।"),
    ("The weather is nice today.", "आज मौसम अच्छा है।"),
    ("Water is essential for life.", "जीवन के लिए पानी आवश्यक है।"),
    ("Open the door.", "दरवाजा खोलो।"),
    ("Close the window.", "खिड़की बंद करो।"),
    ("I am going to school.", "मैं स्कूल जा रहा हूँ।"),
    ("She is reading a book.", "वह एक किताब पढ़ रही है।"),
    ("We are eating food.", "हम खाना खा रहे हैं।"),
    ("Time is precious.", "समय कीमती है।"),
    ("See you tomorrow.", "कल मिलते हैं।"),
]


def load_pairs(args) -> list[tuple[str, str]]:
    if args.demo:
        return DEMO_PAIRS * 50

    if args.tsv:
        pairs = []
        with open(args.tsv, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    en, hi = parts[0].strip(), parts[1].strip()
                    if 1 <= len(en.split()) <= 24 and 1 <= len(hi.split()) <= 24:
                        pairs.append((en, hi))
        return pairs[: args.max_samples]

    from datasets import load_dataset

    print("Loading cfilt/iitb-english-hindi from HuggingFace...")
    ds = load_dataset("cfilt/iitb-english-hindi", split="train")
    pairs = []
    for row in ds:
        tr = row["translation"]
        en, hi = tr["en"].strip(), tr["hi"].strip()
        if 1 <= len(en.split()) <= 22 and 1 <= len(hi.split()) <= 22:
            pairs.append((en, hi))
            if len(pairs) >= args.max_samples:
                break
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--max-samples", type=int, default=200000)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--tsv", type=Path, default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args)
    random.Random(args.seed).shuffle(pairs)

    n_val = max(10, int(len(pairs) * args.val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    def write_split(split_name: str, split_pairs: list[tuple[str, str]]):
        with (
            open(args.out_dir / f"{split_name}.en", "w", encoding="utf-8") as fe,
            open(args.out_dir / f"{split_name}.hi", "w", encoding="utf-8") as fh,
        ):
            for en, hi in split_pairs:
                fe.write(en + "\n")
                fh.write(hi + "\n")

    write_split("train", train_pairs)
    write_split("valid", val_pairs)
    print(f"Wrote {len(train_pairs)} train and {len(val_pairs)} valid pairs to {args.out_dir}")

    # Combined corpus for shared SentencePiece training
    spm_corpus = args.out_dir / "spm_corpus.txt"
    with open(spm_corpus, "w", encoding="utf-8") as f:
        for en, hi in train_pairs:
            f.write(en + "\n")
            f.write(hi + "\n")

    model_prefix = str(args.out_dir / "spm_en_hi")
    spm.SentencePieceTrainer.train(
        input=str(spm_corpus),
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
        model_type="unigram",
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        user_defined_symbols=["<hi>", "<te>", "<ta>"],
    )
    print(f"Saved SentencePiece model to {model_prefix}.model")


if __name__ == "__main__":
    main()
