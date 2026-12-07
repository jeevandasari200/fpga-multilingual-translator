# Indic Translator + Nexys A7-100T FPGA Display

A Google-Translate-style web application that translates between **English and 10 Indian languages** (Hindi, Telugu, Tamil, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Urdu) both **online** (MyMemory API) and **offline** (Transformers.js `Xenova/nllb-200-distilled-600M` in-browser + Service Worker caching), paired with a **Digilent Nexys A7-100T** (`xc7a100tcsg324-1`) USB-UART 7-segment display endpoint.

---

## Folder Structure

```text
indic-translator-fpga/
├── index.html                        # Single-file web app + Web Serial FPGA link
├── sw.js                             # Service worker (app shell + CDN/model cache)
├── fpga/
│   ├── rtl/
│   │   ├── uart_scroll_display.v     # 115200 8N1 UART RX, 64B buffer, 7-seg scroll
│   │   └── vga_indic_display.v       # Part 4 extension: 640x480 1-bpp VGA framebuffer
│   ├── constraints/
│   │   └── nexys_a7.xdc              # Nexys A7-100T pinout + 10 ns clock constraint
│   ├── tb/
│   │   └── tb_uart_scroll_display.v  # Self-checking Verilog testbench
│   ├── build.tcl                     # Vivado batch synthesis/impl/bitstream -> out/
│   └── run_sim.tcl                   # Vivado xsim simulation script
└── README.md
```

---

## Honest Architecture & Model Limits
- **Why NLLB-200-600M runs in the browser, not on the FPGA:** `Xenova/nllb-200-distilled-600M` has ~600M parameters (~600 MB quantized). The Artix-7 XC7A100T has **607.5 KB** of on-chip BRAM and **128 MB** of DDR2—the 600M model cannot fit or run on it. Here, the browser runs the neural network and the Nexys A7 acts as the **hardware display endpoint** over USB-UART.
- **If you want real inference on the FPGA later:** Use a tiny **~2.3M-parameter `int8` Encoder–Decoder Transformer** (`d_model=160`, `n_heads=4`, `d_ff=384`, `3+3` layers, `4096` SentencePiece vocab) stored in the 128 MB DDR2 via MIG 7-Series and executed on an 8×8 `DSP48E1` systolic array (~64 DSPs, ~47 BRAM36).

---

## How to Open the Website

Service Workers and Web Serial require `http://localhost` (or `https://`). Do **not** open `index.html` via `file://`.

```bash
cd indic-translator-fpga
python -m http.server 8000
```
Open **http://localhost:8000** in **Google Chrome** or **Microsoft Edge**.

---

## How to Build & Program the FPGA (Vivado)

### 1. Run Simulation (`xsim`)
```bash
cd indic-translator-fpga/fpga
vivado -mode batch -source run_sim.tcl
```

### 2. Generate Bitstream
```bash
cd indic-translator-fpga/fpga
vivado -mode batch -source build.tcl
```
The bitstream is written to `indic-translator-fpga/fpga/out/uart_scroll_display.bit`.

### 3. Program via Vivado Hardware Manager
1. Connect the Nexys A7 micro-USB cable (`PROG/UART`) and power on the board.
2. Open **Vivado → Hardware Manager → Open Target → Auto Connect**.
3. Click **Program Device** and select `fpga/out/uart_scroll_display.bit`.

---

## Testing with a Serial Terminal Before Using the Website
1. Open **PuTTY / Tera Term / CoolTerm** on the Nexys A7 COM port at **115200 baud, 8N1, no flow control**.
2. Send a frame starting with `Ctrl+B` (`0x02`), type `HELLO`, and press `Enter` (`0x0A`) — or send `\x02HELLO\n` from Python:
   ```python
   import serial
   with serial.Serial("COM5", 115200) as s:
       s.write(b"\x02HELLO WORLD\n")
   ```
3. Verify: `LED0` toggles as bytes arrive, `LED1` turns ON, and `HELLO WORLD` scrolls across the 8-digit 7-segment display.

---

## Part 4 Extension: VGA 640×480 Indic Display Trade-offs
[vga_indic_display.v](file:///c:/Users/jeeva/OneDrive/Documents/summer%20project/indic-translator-fpga/fpga/rtl/vga_indic_display.v) is provided as a standalone module.
- **Glyph-Index ROM vs. Bitmap Stream:** Indian scripts (Devanagari, Telugu, Tamil, Urdu) rely on complex OpenType shaping, conjunct ligatures, and vowel matras that a fixed monospace glyph ROM cannot render cleanly.
- **Recommended Approach (Bitmap Stream):** Have the browser render the translated Indic text onto an offscreen `<canvas>` (leveraging the OS's HarfBuzz text shaper) and stream a 1-bpp packed bitmap (`38,400` bytes = ~11 BRAM36 blocks) over UART to `vga_indic_display`.

---

## Troubleshooting
| Issue | Cause / Solution |
| :--- | :--- |
| **"Connect FPGA" button disabled** | Web Serial API is only supported in **Chrome** and **Edge** on desktop (not Firefox/Safari) over `localhost` or `https://`. |
| **Wrong COM port** | Check Windows **Device Manager → Ports (COM & LPT)** for `USB Serial Port (COMx)` (FT2232HQ). Close PuTTY/Arduino/Vivado serial monitors before connecting from the browser. |
| **Garbled 7-segment or `LED0` blinks but `LED1` stays OFF** | Verify `115200 8N1` baud rate and ensure frames start with `0x02` and end with `0x0A`. |
| **Offline model download slow or fails** | `Xenova/nllb-200-distilled-600M` downloads several hundred MB on first use; keep the tab open until the progress bar reaches 100%, after which the Service Worker & browser cache serve it offline. |
| **MyMemory API errors on long text** | MyMemory limits free anonymous requests to ~500 chars/query and has a daily IP quota. The app chunks at `< 450` chars and **Auto** mode automatically falls back to the offline NLLB-200 model if MyMemory fails. |
