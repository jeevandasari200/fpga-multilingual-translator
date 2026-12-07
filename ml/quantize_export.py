"""
Quantize TinyTransformer to int8 weights / int32 biases / power-of-2 shifts,
and export:
  - export/weights_ddr2.bin   (flat DDR2 binary image, 64B aligned)
  - export/weights_ddr2.mem   (Verilog $readmemh byte-hex format)
  - export/weights_ddr2.coe   (Vivado COE format)
  - export/exp_lut.mem        (256 x 8-bit exp LUT for softmax)
  - export/rsqrt_lut.mem      (256 x 16-bit rsqrt LUT for RMSNorm)
  - export/model_manifest.json

Use --dummy to generate a deterministic, calibrated random int8 model
for RTL/hardware bring-up without needing a trained PyTorch checkpoint.
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np


ALIGN = 64  # 64-byte alignment for AXI4 burst efficiency


def align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) // align * align


def generate_luts(out_dir: Path):
    # exp_lut[i] = round(255 * exp(-i / 16.0)), i = 0..255
    exp_lut = [int(round(255.0 * math.exp(-i / 16.0))) for i in range(256)]
    with open(out_dir / "exp_lut.mem", "w") as f:
        for v in exp_lut:
            f.write(f"{v:02x}\n")

    # rsqrt_lut[m] = round(16384 / sqrt(max(m, 1))), m = 0..255 (Q2.14)
    rsqrt_lut = [min(65535, int(round(16384.0 / math.sqrt(max(m, 1))))) for m in range(256)]
    with open(out_dir / "rsqrt_lut.mem", "w") as f:
        for v in rsqrt_lut:
            f.write(f"{v:04x}\n")


def quantize_sym_int8(arr: np.ndarray, scale: float | None = None) -> tuple[np.ndarray, float]:
    if scale is None:
        max_abs = float(np.max(np.abs(arr)))
        scale = max(max_abs / 127.0, 1e-8)
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def nearest_pow2_shift(ratio: float, min_s: int = 4, max_s: int = 20) -> int:
    """Find integer shift s such that 2^(-s) ~= ratio."""
    if ratio <= 0:
        return 8
    s = int(round(-math.log2(ratio)))
    return max(min_s, min(max_s, s))


def build_dummy_tensors(cfg: dict, seed: int = 1234) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    V, D, F, L = cfg["vocab_size"], cfg["d_model"], cfg["d_ff"], cfg["max_seq_len"]
    tensors = {}
    shifts = {}

    tensors["tok_emb"] = rng.integers(-32, 33, size=(V, D), dtype=np.int8)
    tensors["pos_emb"] = rng.integers(-16, 17, size=(L, D), dtype=np.int8)

    for i in range(cfg["n_enc_layers"]):
        p = f"enc.{i}"
        tensors[f"{p}.norm1.w"] = rng.integers(32, 96, size=(D,), dtype=np.int8)
        tensors[f"{p}.norm2.w"] = rng.integers(32, 96, size=(D,), dtype=np.int8)
        for proj in ("q", "k", "v", "o"):
            tensors[f"{p}.attn.{proj}"] = rng.integers(-40, 41, size=(D, D), dtype=np.int8)
        tensors[f"{p}.ffn.w1"] = rng.integers(-40, 41, size=(F, D), dtype=np.int8)
        tensors[f"{p}.ffn.b1"] = rng.integers(-500, 501, size=(F,), dtype=np.int32)
        tensors[f"{p}.ffn.w2"] = rng.integers(-40, 41, size=(D, F), dtype=np.int8)
        tensors[f"{p}.ffn.b2"] = rng.integers(-500, 501, size=(D,), dtype=np.int32)
        shifts[p] = {"norm1": 20, "q": 10, "k": 10, "v": 10, "o": 10, "norm2": 20, "w1": 10, "w2": 11}

    for i in range(cfg["n_dec_layers"]):
        p = f"dec.{i}"
        tensors[f"{p}.norm1.w"] = rng.integers(32, 96, size=(D,), dtype=np.int8)
        tensors[f"{p}.norm2.w"] = rng.integers(32, 96, size=(D,), dtype=np.int8)
        tensors[f"{p}.norm3.w"] = rng.integers(32, 96, size=(D,), dtype=np.int8)
        for attn in ("self", "cross"):
            for proj in ("q", "k", "v", "o"):
                tensors[f"{p}.{attn}.{proj}"] = rng.integers(-40, 41, size=(D, D), dtype=np.int8)
        tensors[f"{p}.ffn.w1"] = rng.integers(-40, 41, size=(F, D), dtype=np.int8)
        tensors[f"{p}.ffn.b1"] = rng.integers(-500, 501, size=(F,), dtype=np.int32)
        tensors[f"{p}.ffn.w2"] = rng.integers(-40, 41, size=(D, F), dtype=np.int8)
        tensors[f"{p}.ffn.b2"] = rng.integers(-500, 501, size=(D,), dtype=np.int32)
        shifts[p] = {
            "norm1": 20, "self_q": 10, "self_k": 10, "self_v": 10, "self_o": 10,
            "norm2": 20, "cross_q": 10, "cross_k": 10, "cross_v": 10, "cross_o": 10,
            "norm3": 20, "w1": 10, "w2": 11,
        }

    tensors["final_norm.w"] = rng.integers(32, 96, size=(D,), dtype=np.int8)
    shifts["final_norm"] = 20
    shifts["attn_score_shift"] = 9  # scales int32 Q*K^T into [-15..0] range for exp_lut
    return tensors, shifts


def quantize_from_torch(ckpt_path: Path) -> tuple[dict, dict, dict]:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sd = ckpt["state_dict"]

    tensors = {}
    shifts = {}
    act_scale = 1.0 / 32.0  # nominal int8 activation scale ([-4.0, +4.0])

    tensors["tok_emb"], emb_s = quantize_sym_int8(sd["tok_emb.weight"].numpy(), scale=act_scale)
    tensors["pos_emb"], _ = quantize_sym_int8(sd["pos_emb.weight"].numpy(), scale=act_scale)

    def q_linear(name_w: str, name_b: str | None = None, s_in: float = act_scale, s_out: float = act_scale):
        w = sd[name_w].numpy()
        qw, sw = quantize_sym_int8(w)
        shift = nearest_pow2_shift((s_in * sw) / s_out)
        if name_b is not None and name_b in sd:
            b = sd[name_b].numpy()
            qb = np.round(b / (s_in * sw)).astype(np.int32)
            return qw, qb, shift
        return qw, shift

    def q_norm(name_w: str):
        w = sd[name_w].numpy()
        # Q0.6 scale so norm_shift = 14 (rsqrt) + 6 (gamma) = 20
        qw = np.clip(np.round(w * 64.0), -127, 127).astype(np.int8)
        return qw, 20

    for i in range(cfg["n_enc_layers"]):
        p = f"enc.{i}"
        tp = f"enc_layers.{i}"
        tensors[f"{p}.norm1.w"], s_n1 = q_norm(f"{tp}.norm1.weight")
        tensors[f"{p}.norm2.w"], s_n2 = q_norm(f"{tp}.norm2.weight")
        s_dict = {"norm1": s_n1, "norm2": s_n2}
        for proj in ("q", "k", "v", "o"):
            qw, sh = q_linear(f"{tp}.self_attn.{proj}_proj.weight")
            tensors[f"{p}.attn.{proj}"] = qw
            s_dict[proj] = sh
        tensors[f"{p}.ffn.w1"], tensors[f"{p}.ffn.b1"], s_dict["w1"] = q_linear(f"{tp}.ffn.w1.weight", f"{tp}.ffn.w1.bias")
        tensors[f"{p}.ffn.w2"], tensors[f"{p}.ffn.b2"], s_dict["w2"] = q_linear(f"{tp}.ffn.w2.weight", f"{tp}.ffn.w2.bias")
        shifts[p] = s_dict

    for i in range(cfg["n_dec_layers"]):
        p = f"dec.{i}"
        tp = f"dec_layers.{i}"
        tensors[f"{p}.norm1.w"], s_n1 = q_norm(f"{tp}.norm1.weight")
        tensors[f"{p}.norm2.w"], s_n2 = q_norm(f"{tp}.norm2.weight")
        tensors[f"{p}.norm3.w"], s_n3 = q_norm(f"{tp}.norm3.weight")
        s_dict = {"norm1": s_n1, "norm2": s_n2, "norm3": s_n3}
        for attn_name, mod_name in (("self", "self_attn"), ("cross", "cross_attn")):
            for proj in ("q", "k", "v", "o"):
                qw, sh = q_linear(f"{tp}.{mod_name}.{proj}_proj.weight")
                tensors[f"{p}.{attn_name}.{proj}"] = qw
                s_dict[f"{attn_name}_{proj}"] = sh
        tensors[f"{p}.ffn.w1"], tensors[f"{p}.ffn.b1"], s_dict["w1"] = q_linear(f"{tp}.ffn.w1.weight", f"{tp}.ffn.w1.bias")
        tensors[f"{p}.ffn.w2"], tensors[f"{p}.ffn.b2"], s_dict["w2"] = q_linear(f"{tp}.ffn.w2.weight", f"{tp}.ffn.w2.bias")
        shifts[p] = s_dict

    tensors["final_norm.w"], shifts["final_norm"] = q_norm("final_norm.weight")
    shifts["attn_score_shift"] = 9
    return cfg, tensors, shifts


def pack_ddr2_image(tensors: dict, out_dir: Path) -> dict:
    buf = bytearray()
    offsets = {}

    for name, arr in tensors.items():
        raw = arr.astype("<i4" if arr.dtype == np.int32 else "i1").tobytes()
        off = align_up(len(buf), ALIGN)
        if off > len(buf):
            buf.extend(b"\x00" * (off - len(buf)))
        offsets[name] = {
            "offset": off,
            "bytes": len(raw),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
        buf.extend(raw)

    # Pad final size to 64-byte boundary
    end_pad = align_up(len(buf), ALIGN) - len(buf)
    buf.extend(b"\x00" * end_pad)

    bin_path = out_dir / "weights_ddr2.bin"
    bin_path.write_bytes(buf)

    # Verilog $readmemh byte-addressed file
    with open(out_dir / "weights_ddr2.mem", "w") as f:
        for b in buf:
            f.write(f"{b:02x}\n")

    # Vivado .coe (32-bit little-endian words)
    with open(out_dir / "weights_ddr2.coe", "w") as f:
        f.write("memory_initialization_radix=16;\nmemory_initialization_vector=\n")
        words = [
            f"{int.from_bytes(buf[i : i + 4], 'little'):08x}"
            for i in range(0, len(buf), 4)
        ]
        f.write(",\n".join(words) + ";\n")

    return offsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--dummy", action="store_true", help="Generate deterministic dummy int8 weights for RTL verification")
    ap.add_argument("--out-dir", type=Path, default=Path("export"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generate_luts(args.out_dir)

    if args.dummy or args.ckpt is None:
        cfg = {
            "vocab_size": 4096,
            "d_model": 160,
            "n_heads": 4,
            "d_ff": 384,
            "n_enc_layers": 3,
            "n_dec_layers": 3,
            "max_seq_len": 32,
            "pad_id": 0,
            "unk_id": 1,
            "bos_id": 2,
            "eos_id": 3,
        }
        tensors, shifts = build_dummy_tensors(cfg)
    else:
        cfg, tensors, shifts = quantize_from_torch(args.ckpt)

    offsets = pack_ddr2_image(tensors, args.out_dir)
    manifest = {
        "config": cfg,
        "shifts": shifts,
        "tensors": offsets,
        "total_bytes": (args.out_dir / "weights_ddr2.bin").stat().st_size,
    }
    (args.out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {manifest['total_bytes']:,} bytes ({manifest['total_bytes']/1024/1024:.2f} MB) to {args.out_dir}")


if __name__ == "__main__":
    main()
