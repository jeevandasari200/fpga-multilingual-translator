"""
PC Host Application for Nexys A7-100T Edge AI English -> Hindi Translator.
Protocol: [0xAA][CMD][LEN_L][LEN_H][PAYLOAD...][CHK] (CHK = XOR of CMD, LEN_L, LEN_H, PAYLOAD)

Usage:
  1. Load weights to DDR2:
     python host/fpga_translate.py --port COM5 --load-weights export/weights_ddr2.bin
  2. Interactive translation:
     python host/fpga_translate.py --port COM5 --spm data/spm_en_hi.model
  3. CPU vs FPGA benchmark:
     python host/fpga_translate.py --port COM5 --spm data/spm_en_hi.model --benchmark data/valid.en data/valid.hi
"""

import argparse
from pathlib import Path
import struct
import sys
import time
import serial

FRAME_START = 0xAA
CMD_PING = 0x01
CMD_LOAD_WEIGHTS = 0x02
CMD_SET_BANK = 0x03
CMD_TRANSLATE = 0x04
RSP_NACK = 0xEE

LANG_TAGS = {0: "<hi>", 1: "<te>", 2: "<ta>"}


def build_frame(cmd: int, payload: bytes = b"") -> bytes:
    hdr = struct.pack("<BBH", FRAME_START, cmd, len(payload))
    body = hdr[1:] + payload
    chk = 0
    for b in body:
        chk ^= b
    return hdr + bytes([chk])


def read_frame(ser: serial.Serial, timeout_s: float = 10.0) -> tuple[int, bytes]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        b = ser.read(1)
        if b and b[0] == FRAME_START:
            break
    else:
        raise TimeoutError("Timed out waiting for FPGA response start byte 0xAA")

    hdr = ser.read(3)
    if len(hdr) < 3:
        raise TimeoutError("Incomplete response header")
    cmd, length = struct.unpack("<BH", hdr)
    payload = ser.read(length)
    if len(payload) < length:
        raise TimeoutError("Incomplete response payload")
    chk_byte = ser.read(1)
    if not chk_byte:
        raise TimeoutError("Missing checksum byte")

    chk = cmd ^ (length & 0xFF) ^ ((length >> 8) & 0xFF)
    for x in payload:
        chk ^= x
    if chk != chk_byte[0]:
        raise ValueError(f"Checksum mismatch: got {chk_byte[0]:#x}, expected {chk:#x}")
    return cmd, payload


def cmd_ping(ser: serial.Serial) -> int:
    ser.write(build_frame(CMD_PING))
    rsp_cmd, pay = read_frame(ser)
    if rsp_cmd == RSP_NACK:
        raise RuntimeError("FPGA returned NACK to PING")
    return pay[0] if pay else 0


def cmd_load_weights(ser: serial.Serial, bin_path: Path, bank_id: int = 0, chunk_size: int = 4096):
    data = bin_path.read_bytes()
    base_addr = bank_id * 0x0040_0000
    total = len(data)
    t0 = time.perf_counter()
    for off in range(0, total, chunk_size):
        chunk = data[off : off + chunk_size]
        # Pad final chunk to 8-byte AXI beat boundary
        if len(chunk) % 8 != 0:
            chunk += b"\x00" * (8 - len(chunk) % 8)
        payload = struct.pack("<I", base_addr + off) + chunk
        ser.write(build_frame(CMD_LOAD_WEIGHTS, payload))
        rsp_cmd, _ = read_frame(ser, timeout_s=5.0)
        if rsp_cmd != (CMD_LOAD_WEIGHTS | 0x80):
            raise RuntimeError(f"Weight load failed at offset {off:#x}")
        pct = min(100.0, (off + len(chunk)) * 100.0 / total)
        print(f"\rLoading DDR2 bank {bank_id}: {pct:5.1f}% ({off + len(chunk):,}/{total:,} B)", end="", flush=True)
    dt = time.perf_counter() - t0
    print(f"\nLoaded {total:,} bytes in {dt:.2f} s ({total / 1024 / dt:.1f} KB/s)")


def cmd_translate(ser: serial.Serial, token_ids: list[int]) -> tuple[list[int], float]:
    token_ids = token_ids[:32]
    payload = bytes([len(token_ids)]) + b"".join(struct.pack("<H", t) for t in token_ids)
    t0 = time.perf_counter()
    ser.write(build_frame(CMD_TRANSLATE, payload))
    rsp_cmd, pay = read_frame(ser, timeout_s=15.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if rsp_cmd == RSP_NACK:
        raise RuntimeError(f"FPGA NACK: {pay}")
    n_out = pay[0]
    out_ids = [struct.unpack_from("<H", pay, 1 + 2 * i)[0] for i in range(n_out)]
    return out_ids, dt_ms


def run_cpu_benchmark(en_path: Path, hi_path: Path, spm_path: Path, export_dir: Path, n_samples: int = 20):
    import sentencepiece as spm
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
    from golden_infer import IntegerTinyTransformer

    sp = spm.SentencePieceProcessor(model_file=str(spm_path))
    eng = IntegerTinyTransformer(export_dir)

    with open(en_path, "r", encoding="utf-8") as fe, open(hi_path, "r", encoding="utf-8") as fh:
        pairs = list(zip(fe, fh))[:n_samples]

    hyps, refs = [], []
    t0 = time.perf_counter()
    total_tok = 0
    for en, hi in pairs:
        ids = [sp.piece_to_id("<hi>")] + sp.encode(en.strip(), out_type=int)[:30] + [sp.eos_id()]
        out_ids = eng.greedy_decode(ids)
        total_tok += len(out_ids)
        clean = [t for t in out_ids if t not in (sp.pad_id(), sp.bos_id(), sp.eos_id())]
        hyps.append(sp.decode(clean))
        refs.append(hi.strip())
    dt = time.perf_counter() - t0

    chrf = 0.0
    try:
        import sacrebleu
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    except Exception:
        pass
    print(f"[CPU int8 Golden] {len(pairs)} sentences, {total_tok} tokens in {dt:.2f} s "
          f"({dt*1000/max(1,total_tok):.2f} ms/tok) | chrF={chrf:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=str, default="COM3")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--bank", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--spm", type=Path, default=Path("data/spm_en_hi.model"))
    ap.add_argument("--load-weights", type=Path, default=None)
    ap.add_argument("--benchmark", nargs=2, type=Path, default=None, metavar=("VALID_EN", "VALID_HI"))
    ap.add_argument("--export-dir", type=Path, default=Path("export"))
    args = ap.parse_args()

    if args.benchmark:
        run_cpu_benchmark(args.benchmark[0], args.benchmark[1], args.spm, args.export_dir)
        return

    with serial.Serial(args.port, args.baud, timeout=0.5) as ser:
        status = cmd_ping(ser)
        print(f"Connected to Nexys A7 on {args.port} @ {args.baud} baud (status={status})")

        ser.write(build_frame(CMD_SET_BANK, bytes([args.bank])))
        read_frame(ser)

        if args.load_weights:
            cmd_load_weights(ser, args.load_weights, bank_id=args.bank)

        if not args.spm.exists():
            print(f"SentencePiece model not found at {args.spm}; exiting.")
            return

        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(args.spm))
        lang_id = sp.piece_to_id(LANG_TAGS[args.bank])

        print(f"Interactive English -> {LANG_TAGS[args.bank]} Translator (type 'quit' to exit)")
        while True:
            try:
                text = input("\nEN> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text or text.lower() in ("quit", "exit"):
                break

            src_ids = [lang_id] + sp.encode(text, out_type=int)[:30] + [sp.eos_id()]
            out_ids, lat_ms = cmd_translate(ser, src_ids)
            clean = [t for t in out_ids if t not in (sp.pad_id(), sp.bos_id(), sp.eos_id())]
            print(f"HI> {sp.decode(clean)}")
            print(f"    [{len(out_ids)} tokens, {lat_ms:.1f} ms round-trip]")


if __name__ == "__main__":
    main()
