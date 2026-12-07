"""
Bit-exact integer-only golden reference inference for TinyTransformer.
Matches the Nexys A7 SystemVerilog accelerator bit-for-bit:
  - int8 activations and weights
  - int32 accumulators and biases
  - Power-of-two arithmetic right shifts (>>) + [-128, 127] saturation
  - LUT-based RMSNorm (rsqrt_lut.mem) and Softmax (exp_lut.mem)
  - KV-cached greedy autoregressive decoding
"""

import argparse
import json
from pathlib import Path
import numpy as np


def sat_int8(x: np.ndarray | int) -> np.ndarray | int:
    return np.clip(x, -128, 127).astype(np.int8)


def load_mem_hex(path: Path) -> list[int]:
    with open(path, "r") as f:
        return [int(line.strip(), 16) for line in f if line.strip()]


class IntegerTinyTransformer:
    def __init__(self, export_dir: Path):
        self.export_dir = export_dir
        self.manifest = json.loads((export_dir / "model_manifest.json").read_text())
        self.cfg = self.manifest["config"]
        self.shifts = self.manifest["shifts"]
        self.ddr = (export_dir / "weights_ddr2.bin").read_bytes()
        self.exp_lut = np.array(load_mem_hex(export_dir / "exp_lut.mem"), dtype=np.int32)
        self.rsqrt_lut = np.array(load_mem_hex(export_dir / "rsqrt_lut.mem"), dtype=np.int32)

    def _get(self, name: str) -> np.ndarray:
        meta = self.manifest["tensors"][name]
        off = meta["offset"]
        nbytes = meta["bytes"]
        dtype = np.int32 if meta["dtype"] == "int32" else np.int8
        arr = np.frombuffer(self.ddr, dtype=dtype, count=nbytes // np.dtype(dtype).itemsize, offset=off)
        return arr.reshape(meta["shape"])

    def rmsnorm(self, x: np.ndarray, gamma: np.ndarray, shift: int) -> np.ndarray:
        """
        x: int8 [L, D] or [D]
        gamma: int8 [D]
        Exact hardware-matched integer RMSNorm.
        """
        orig_1d = x.ndim == 1
        if orig_1d:
            x = x[None, :]
        L, D = x.shape
        out = np.zeros((L, D), dtype=np.int8)
        for t in range(L):
            row = x[t].astype(np.int32)
            sq_sum = int(np.sum(row * row))
            # 1/160 ~= 102/16384
            ms = max(1, (sq_sum * 102) >> 14)
            m = ms
            k = 0
            while m >= 256:
                m >>= 2
                k += 1
            inv_rms = int(self.rsqrt_lut[m]) >> k
            # Multiply x_i * inv_rms * gamma_i in int32/int64 then arithmetic right shift
            scaled = (row * inv_rms * gamma.astype(np.int32)) >> shift
            out[t] = sat_int8(scaled)
        return out[0] if orig_1d else out

    def linear(self, x: np.ndarray, w: np.ndarray, shift: int, bias: np.ndarray | None = None, requant: bool = True) -> np.ndarray:
        """
        x: int8 [..., in_f]
        w: int8 [out_f, in_f]
        Returns int8 if requant=True else raw int32.
        """
        acc = x.astype(np.int32) @ w.astype(np.int32).T
        if bias is not None:
            acc = acc + bias.astype(np.int32)
        if not requant:
            return acc
        return sat_int8(acc >> shift)

    def int_softmax(self, scores_1d: np.ndarray) -> np.ndarray:
        """
        scores_1d: int32 [Lk] (already scaled by attn_score_shift, masked slots = -32768)
        Returns uint8/int32 probabilities in [0, 127].
        """
        m = int(np.max(scores_1d))
        diffs = np.clip(m - scores_1d, 0, 255).astype(np.int32)
        exps = self.exp_lut[diffs]
        s = max(1, int(np.sum(exps)))
        return (exps * 127) // s

    def mha(
        self,
        q_in: np.ndarray,
        k_seq: np.ndarray,
        v_seq: np.ndarray,
        wq: np.ndarray,
        wk: np.ndarray | None,
        wv: np.ndarray | None,
        wo: np.ndarray,
        sq: int,
        sk: int,
        sv: int,
        so: int,
        causal_len: int | None = None,
        pad_mask: np.ndarray | None = None,
        k_cached: np.ndarray | None = None,
        v_cached: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        H = self.cfg["n_heads"]
        Dh = self.cfg["d_model"] // H
        Lq = q_in.shape[0]

        q = self.linear(q_in, wq, sq).reshape(Lq, H, Dh)
        k = k_cached if k_cached is not None else self.linear(k_seq, wk, sk).reshape(-1, H, Dh)
        v = v_cached if v_cached is not None else self.linear(v_seq, wv, sv).reshape(-1, H, Dh)
        Lk = k.shape[0]

        score_shift = self.shifts["attn_score_shift"]
        ctx = np.zeros((Lq, H, Dh), dtype=np.int8)

        for h in range(H):
            qh = q[:, h, :].astype(np.int32)
            kh = k[:, h, :].astype(np.int32)
            vh = v[:, h, :].astype(np.int32)
            raw_scores = (qh @ kh.T) >> score_shift  # [Lq, Lk]
            for i in range(Lq):
                row = raw_scores[i].copy()
                if causal_len is not None:
                    # During single-step decode, causal_len is current step index + 1; in full-seq, i+1
                    limit = (i + 1) if Lq > 1 else causal_len
                    row[limit:] = -32768
                if pad_mask is not None:
                    row[pad_mask] = -32768
                probs = self.int_softmax(row)  # [Lk]
                c = (probs @ vh) >> 7
                ctx[i, h, :] = sat_int8(c)

        ctx_flat = ctx.reshape(Lq, self.cfg["d_model"])
        out = self.linear(ctx_flat, wo, so)
        return out, k, v

    def encode(self, src_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        L = len(src_ids)
        tok_emb = self._get("tok_emb")
        pos_emb = self._get("pos_emb")
        pad_mask = np.array([tid == self.cfg["pad_id"] for tid in src_ids], dtype=bool)

        x = sat_int8(tok_emb[src_ids].astype(np.int32) + pos_emb[:L].astype(np.int32))
        for i in range(self.cfg["n_enc_layers"]):
            p = f"enc.{i}"
            sh = self.shifts[p]
            h = self.rmsnorm(x, self._get(f"{p}.norm1.w"), sh["norm1"])
            attn_out, _, _ = self.mha(
                h, h, h,
                self._get(f"{p}.attn.q"), self._get(f"{p}.attn.k"),
                self._get(f"{p}.attn.v"), self._get(f"{p}.attn.o"),
                sh["q"], sh["k"], sh["v"], sh["o"],
                pad_mask=pad_mask,
            )
            x = sat_int8(x.astype(np.int32) + attn_out.astype(np.int32))

            h2 = self.rmsnorm(x, self._get(f"{p}.norm2.w"), sh["norm2"])
            ff1 = self.linear(h2, self._get(f"{p}.ffn.w1"), sh["w1"], self._get(f"{p}.ffn.b1"))
            ff1 = np.maximum(ff1, 0).astype(np.int8)  # ReLU
            ff2 = self.linear(ff1, self._get(f"{p}.ffn.w2"), sh["w2"], self._get(f"{p}.ffn.b2"))
            x = sat_int8(x.astype(np.int32) + ff2.astype(np.int32))
        return x, pad_mask

    def greedy_decode(self, src_ids: list[int], max_len: int | None = None, trace: dict | None = None) -> list[int]:
        max_len = max_len or self.cfg["max_seq_len"]
        enc_out, src_pad_mask = self.encode(src_ids)
        if trace is not None:
            trace["enc_out_sum"] = int(enc_out.astype(np.int32).sum())

        tok_emb = self._get("tok_emb")
        pos_emb = self._get("pos_emb")
        n_dec = self.cfg["n_dec_layers"]

        # Precompute cross-attention K, V for all decoder layers
        cross_kv = []
        for i in range(n_dec):
            p = f"dec.{i}"
            sh = self.shifts[p]
            H = self.cfg["n_heads"]
            Dh = self.cfg["d_model"] // H
            k_c = self.linear(enc_out, self._get(f"{p}.cross.k"), sh["cross_k"]).reshape(-1, H, Dh)
            v_c = self.linear(enc_out, self._get(f"{p}.cross.v"), sh["cross_v"]).reshape(-1, H, Dh)
            cross_kv.append((k_c, v_c))

        # Self-attention KV cache per decoder layer
        self_k_cache = [None] * n_dec
        self_v_cache = [None] * n_dec

        out_tokens = [self.cfg["bos_id"]]
        for step in range(max_len - 1):
            cur_tok = out_tokens[-1]
            x = sat_int8(tok_emb[cur_tok].astype(np.int32) + pos_emb[step].astype(np.int32))[None, :]

            for i in range(n_dec):
                p = f"dec.{i}"
                sh = self.shifts[p]
                h1 = self.rmsnorm(x, self._get(f"{p}.norm1.w"), sh["norm1"])
                H = self.cfg["n_heads"]
                Dh = self.cfg["d_model"] // H
                k_new = self.linear(h1, self._get(f"{p}.self.k"), sh["self_k"]).reshape(1, H, Dh)
                v_new = self.linear(h1, self._get(f"{p}.self.v"), sh["self_v"]).reshape(1, H, Dh)
                if self_k_cache[i] is None:
                    self_k_cache[i] = k_new
                    self_v_cache[i] = v_new
                else:
                    self_k_cache[i] = np.concatenate([self_k_cache[i], k_new], axis=0)
                    self_v_cache[i] = np.concatenate([self_v_cache[i], v_new], axis=0)

                sa_out, _, _ = self.mha(
                    h1, h1, h1,
                    self._get(f"{p}.self.q"), None, None, self._get(f"{p}.self.o"),
                    sh["self_q"], sh["self_k"], sh["self_v"], sh["self_o"],
                    causal_len=step + 1,
                    k_cached=self_k_cache[i],
                    v_cached=self_v_cache[i],
                )
                x = sat_int8(x.astype(np.int32) + sa_out.astype(np.int32))

                h2 = self.rmsnorm(x, self._get(f"{p}.norm2.w"), sh["norm2"])
                ca_out, _, _ = self.mha(
                    h2, enc_out, enc_out,
                    self._get(f"{p}.cross.q"), None, None, self._get(f"{p}.cross.o"),
                    sh["cross_q"], sh["cross_k"], sh["cross_v"], sh["cross_o"],
                    pad_mask=src_pad_mask,
                    k_cached=cross_kv[i][0],
                    v_cached=cross_kv[i][1],
                )
                x = sat_int8(x.astype(np.int32) + ca_out.astype(np.int32))

                h3 = self.rmsnorm(x, self._get(f"{p}.norm3.w"), sh["norm3"])
                ff1 = self.linear(h3, self._get(f"{p}.ffn.w1"), sh["w1"], self._get(f"{p}.ffn.b1"))
                ff1 = np.maximum(ff1, 0).astype(np.int8)
                ff2 = self.linear(ff1, self._get(f"{p}.ffn.w2"), sh["w2"], self._get(f"{p}.ffn.b2"))
                x = sat_int8(x.astype(np.int32) + ff2.astype(np.int32))

            x_final = self.rmsnorm(x[0], self._get("final_norm.w"), self.shifts["final_norm"])
            logits = self.linear(x_final, tok_emb, shift=0, requant=False)  # int32 [4096]
            next_tok = int(np.argmax(logits))
            out_tokens.append(next_tok)
            if next_tok == self.cfg["eos_id"]:
                break

        if trace is not None:
            trace["out_tokens"] = out_tokens
        return out_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=Path("export"))
    ap.add_argument("--tokens", type=int, nargs="+", default=[4, 12, 45, 78, 3])
    ap.add_argument("--dump-trace", type=Path, default=None)
    args = ap.parse_args()

    engine = IntegerTinyTransformer(args.export_dir)
    trace = {} if args.dump_trace else None
    out = engine.greedy_decode(args.tokens, trace=trace)
    print(f"Input tokens : {args.tokens}")
    print(f"Output tokens: {out}")
    if args.dump_trace:
        args.dump_trace.write_text(json.dumps(trace, indent=2))
        print(f"Wrote golden trace to {args.dump_trace}")


if __name__ == "__main__":
    main()
