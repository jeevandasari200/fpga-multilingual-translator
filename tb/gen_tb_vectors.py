"""
Generate bit-exact golden test vectors for RTL module testbenches
(tb_rmsnorm.sv and tb_softmax.sv) from ml/golden_infer.py.
"""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from golden_infer import IntegerTinyTransformer


def main():
    export_dir = Path("export")
    out_dir = Path("tb/vectors")
    out_dir.mkdir(parents=True, exist_ok=True)

    eng = IntegerTinyTransformer(export_dir)
    rng = np.random.default_rng(7)

    # 1. RMSNorm golden vector (D=160, shift=20)
    x_rms = rng.integers(-64, 65, size=(160,), dtype=np.int8)
    gamma = rng.integers(32, 96, size=(160,), dtype=np.int8)
    y_rms = eng.rmsnorm(x_rms, gamma, shift=20)

    with open(out_dir / "rms_x.mem", "w") as fx, \
         open(out_dir / "rms_g.mem", "w") as fg, \
         open(out_dir / "rms_y_gold.mem", "w") as fy:
        for v in x_rms:
            fx.write(f"{int(v) & 0xFF:02x}\n")
        for v in gamma:
            fg.write(f"{int(v) & 0xFF:02x}\n")
        for v in y_rms:
            fy.write(f"{int(v) & 0xFF:02x}\n")

    # 2. Softmax golden vector (seq_len=16)
    scores = rng.integers(-12, 4, size=(16,), dtype=np.int32)
    probs = eng.int_softmax(scores)

    with open(out_dir / "sm_scores.mem", "w") as fs, \
         open(out_dir / "sm_probs_gold.mem", "w") as fp:
        for v in scores:
            fs.write(f"{int(v) & 0xFFFFFFFF:08x}\n")
        for v in probs:
            fp.write(f"{int(v) & 0xFF:02x}\n")

    print(f"Generated golden vectors in {out_dir}")


if __name__ == "__main__":
    main()
