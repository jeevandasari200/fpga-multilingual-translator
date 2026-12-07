# Edge AI Accelerator & Small Language Model for Indian Language Processing on Nexys A7-100T

Complete FPGA + ML co-design project implementing a **2.32M-parameter `int8` Encoder–Decoder Transformer** for **English → Hindi** translation (extensible to Telugu `<te>` and Tamil `<ta>` via DDR2 language banks) on a **Digilent Nexys A7-100T (`xc7a100tcsg324-1`)**, connected to a PC over USB-UART.

---

## Project Structure

```text
├── ml/
│   ├── requirements.txt       # Python dependencies
│   ├── model.py               # TinyTransformer (Pre-LN RMSNorm, ReLU FFN, tied emb)
│   ├── train_spm.py           # Corpus prep + 4096-vocab SentencePiece training
│   ├── train.py               # PyTorch training loop + chrF validation
│   ├── quantize_export.py     # int8/int32/pow2-shift quantization + DDR2/LUT export
│   └── golden_infer.py        # Bit-exact integer-only reference inference
├── rtl/
│   ├── accel_pkg.sv           # Hyperparameters, UART opcodes, DDR2 memory map
│   ├── uart_rx.sv / uart_tx.sv# 8N1 UART transceiver (default 921,600 baud)
│   ├── cmd_parser.sv          # Framed UART protocol + DDR2 loader + status
│   ├── seven_seg_ctrl.sv      # 8-digit 7-segment display (IDLE/LOAD/EN/DE/DONE/ERR)
│   ├── systolic_pe.sv         # DSP48E1 int8×int8→int32 MAC PE
│   ├── systolic_array_8x8.sv  # 8×8 output-stationary systolic array (64 DSP48E1s)
│   ├── requant_unit.sv        # int32 + bias → arithmetic right shift → int8 sat
│   ├── rmsnorm_unit.sv        # Integer RMSNorm using 256-entry rsqrt_lut.mem
│   ├── softmax_unit.sv        # Integer Softmax using 256-entry exp_lut.mem + 16b div
│   ├── kv_cache_bram.sv       # BRAM scratchpad & encoder/decoder KV caches
│   ├── axi_ddr2_master.sv     # AXI4 64-bit burst read/write master
│   ├── transformer_core.sv    # Encoder/decoder/greedy-decode control FSM
│   └── nexys_a7_top.sv        # Board-level top module (MIG + UART + I/O)
├── tb/
│   ├── gen_tb_vectors.py      # Generates golden vectors from ml/golden_infer.py
│   ├── tb_systolic.sv         # 8×8 systolic array self-checking testbench
│   ├── tb_rmsnorm.sv          # RMSNorm bit-exactness testbench
│   ├── tb_softmax.sv          # Softmax bit-exactness testbench
│   ├── tb_uart_cmd.sv         # UART framing protocol testbench
│   ├── tb_full_pipeline.sv    # Full-pipeline testbench with behavioral AXI4 DDR2 RAM
│   └── run_sim.tcl            # Vivado xsim batch simulation script
├── fpga/
│   ├── Nexys-A7-100T-Master.xdc
│   └── build_nexys_a7.tcl     # Vivado batch synthesis, impl & bitstream script
└── host/
    └── fpga_translate.py      # pyserial interactive translator + weight loader + CPU bench
```

---

## Step-by-Step Setup & Execution

### 1. Train & Export the Model (PC)
```bash
pip install -r ml/requirements.txt

# 1a. Train SentencePiece tokenizer (use --demo for quick test, or omit for IIT-B corpus)
python ml/train_spm.py --out-dir data --vocab-size 4096

# 1b. Train TinyTransformer
python ml/train.py --data-dir data --spm-model data/spm_en_hi.model --epochs 20

# 1c. Quantize & export DDR2 binary + LUTs (or use --dummy for instant hardware bring-up)
python ml/quantize_export.py --ckpt checkpoints/tiny_en_hi.pt --out-dir export

# 1d. Verify bit-exact integer inference
python ml/golden_infer.py --export-dir export --tokens 4 12 45 78 3
```

### 2. Run RTL Simulation (Vivado `xsim`)
```bash
python tb/gen_tb_vectors.py
vivado -mode batch -source tb/run_sim.tcl
```

### 3. Build Bitstream & Program Nexys A7-100T
1. Download Digilent's `mig_a.prj` for Nexys A7-100T DDR2 and place it at `fpga/mig_a.prj` (or configure `mig_7series_0` in Vivado IP Catalog with 64-bit AXI4 slave and 100 MHz `ui_clk`).
2. Build the bitstream:
   ```bash
   vivado -mode batch -source fpga/build_nexys_a7.tcl
   ```
3. Program the board via **Vivado Hardware Manager**:
   - Connect the Nexys A7 micro-USB (`PROG/UART`) and power it on.
   - Open **Hardware Manager → Open Target → Auto Connect → Program Device** and select `fpga/nexys_a7_translator.bit`.
   - Confirm `LED[3]` (`mig_calib_done`) turns **ON** and the 7-segment display shows `IdLE H 00`.

### 4. Load Weights & Translate over UART
```bash
# Load 2.23 MB weights into DDR2 Bank 0 (Hindi)
python host/fpga_translate.py --port COM5 --baud 921600 --load-weights export/weights_ddr2.bin

# Start interactive English -> Hindi translation
python host/fpga_translate.py --port COM5 --baud 921600 --spm data/spm_en_hi.model
```

---

## Board Status Indicators
- **7-Segment Display:** `[Status: IdLE / LoAd / En / dE / donE / Err] [Lang: H/t/A] [Out Tokens]`
- **LEDs:**
  - `LED[2:0]`: FSM Status (`0=IDLE`, `1=LOAD`, `2=ENCODE`, `3=DECODE`, `4=DONE`, `5=ERROR`)
  - `LED[3]`: `mig_calib_done` (must be ON before loading weights)
  - `LED[4]`: UART checksum / framing error
  - `LED[6:5]`: Active language bank (`0=Hindi`, `1=Telugu`, `2=Tamil`)
  - `LED[12:7]`: Generated output token count
- **Switches:** `SW[15]=1` overrides UART bank selection using `SW[1:0]`.

---

## Timing Closure & Known Limitations
- **Timing Closure:** The 8×8 systolic array uses `(* use_dsp = "yes" *)` so each MAC maps to a dedicated `DSP48E1` slice. Running the accelerator core directly on MIG's `ui_clk` (100 MHz) avoids cross-clock AXI CDC overhead. If WNS is negative on the `rmsnorm_unit` 3-input multiply (`x * inv_rms * gamma`), add 1 pipeline register stage between `x * inv_rms` and `* gamma`.
- **DDR2 Volatility:** DDR2 loses weights on power cycle; re-run `--load-weights` after reprogramming.
- **Model Scope:** At 2.32M parameters, translation quality is suited for short conversational sentences ($\le 32$ tokens).

---

## Troubleshooting
| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `LED[3]` (`mig_calib_done`) stays OFF | `clk_wiz_0` 200 MHz ref clock or `mig_a.prj` mismatch | Verify `clk_200mhz` locked and `mig_7series_0` uses Nexys A7-100T DDR2 `MT47H64M16HR-25E` preset. |
| UART timeout / garbled bytes | Baud rate mismatch or wrong COM port | Ensure `BAUD_RATE` in `nexys_a7_top.sv` (default `921600`) matches `--baud` in `fpga_translate.py`. |
| `LED[4]` turns ON (NACK `0xEE`) | UART packet corruption or bad checksum | Lower baud rate to `115200` if using a noisy USB hub/cable. |
| `tb_rmsnorm` / `tb_softmax` `$readmemh` error | Simulator launched from wrong working directory | Run `vivado -mode batch -source tb/run_sim.tcl` from the repository root. |
