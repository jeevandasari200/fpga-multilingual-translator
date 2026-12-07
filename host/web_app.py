"""
Simple Web UI for the Nexys A7-100T Edge AI English -> Hindi Translator.
Runs with Python's built-in http.server (no Flask/FastAPI required).

Supports two backends:
  1. CPU Golden (int8): Bit-exact integer inference via ml/golden_infer.py (works without FPGA)
  2. Nexys A7 FPGA (UART): Connects via pyserial to the FPGA accelerator

Usage:
  python host/web_app.py --port 8000
  Then open http://localhost:8000 in your browser.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "ml"))
sys.path.insert(0, str(ROOT_DIR / "host"))

from golden_infer import IntegerTinyTransformer

try:
    import sentencepiece as spm
except ImportError:
    spm = None

try:
    import serial
    import serial.tools.list_ports
    import fpga_translate as fpga
except ImportError:
    serial = None
    fpga = None

LANG_TAGS = {0: "<hi>", 1: "<te>", 2: "<ta>"}
LANG_NAMES = {0: "Hindi", 1: "Telugu", 2: "Tamil"}


class AppState:
    def __init__(self, export_dir: Path, spm_path: Path):
        self.export_dir = export_dir
        self.spm_path = spm_path
        self.engine = IntegerTinyTransformer(export_dir) if (export_dir / "model_manifest.json").exists() else None
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_path)) if (spm and spm_path.exists()) else None

    def encode_text(self, text: str, bank: int) -> list[int]:
        if self.sp is not None:
            lang_id = self.sp.piece_to_id(LANG_TAGS.get(bank, "<hi>"))
            return [lang_id] + self.sp.encode(text, out_type=int)[:30] + [self.sp.eos_id()]
        # Fallback if SentencePiece model not trained yet: deterministic byte-level token IDs
        return [4 + (b % 250) for b in text.encode("utf-8")[:30]] + [3]

    def decode_tokens(self, ids: list[int]) -> str:
        if self.sp is not None:
            clean = [t for t in ids if t not in (self.sp.pad_id(), self.sp.bos_id(), self.sp.eos_id())]
            return self.sp.decode(clean)
        return f"[No SentencePiece model loaded — raw token IDs: {ids}]"


APP_STATE: AppState | None = None

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Nexys A7 Edge AI Translator</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
    --green: #34d399; --amber: #fbbf24; --red: #f87171;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); display: flex; justify-content: center; padding: 28px 16px; }
  .wrap { width: 100%; max-width: 820px; }
  h1 { margin: 0 0 4px; font-size: 1.5rem; }
  .sub { color: var(--muted); font-size: 0.9rem; margin-bottom: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 16px; }
  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
  label { font-size: 0.8rem; color: var(--muted); display: block; margin-bottom: 4px; }
  select, input, textarea {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 12px; font-size: 0.95rem;
  }
  textarea { width: 100%; min-height: 92px; resize: vertical; }
  button {
    background: var(--accent); color: #0f172a; border: none; border-radius: 8px;
    padding: 10px 18px; font-weight: 600; cursor: pointer; font-size: 0.92rem;
  }
  button.secondary { background: #334155; color: var(--text); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .out-box {
    background: #0f172a; border: 1px solid var(--border); border-radius: 8px;
    padding: 14px; min-height: 80px; font-size: 1.15rem; line-height: 1.5;
  }
  .meta { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 10px; font-size: 0.82rem; color: var(--muted); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
  .ok { background: rgba(52,211,153,0.15); color: var(--green); }
  .warn { background: rgba(251,191,36,0.15); color: var(--amber); }
  .err { background: rgba(248,113,113,0.15); color: var(--red); }
</style>
</head>
<body>
<div class="wrap">
  <h1>Nexys A7-100T Edge AI Translator</h1>
  <div class="sub">2.32M-param int8 TinyTransformer &bull; English &rarr; Hindi / Telugu / Tamil</div>

  <div class="card">
    <div class="row">
      <div>
        <label>Backend</label>
        <select id="backend" onchange="toggleFpgaOpts()">
          <option value="cpu">CPU Golden (int8 Bit-Exact)</option>
          <option value="fpga">Nexys A7 FPGA (USB-UART)</option>
        </select>
      </div>
      <div>
        <label>Target Language Bank</label>
        <select id="bank">
          <option value="0">Bank 0: Hindi (&lt;hi&gt;)</option>
          <option value="1">Bank 1: Telugu (&lt;te&gt;)</option>
          <option value="2">Bank 2: Tamil (&lt;ta&gt;)</option>
        </select>
      </div>
      <div id="fpga-opts" style="display:none; gap:12px; align-items:flex-end;">
        <div>
          <label>COM Port</label>
          <input id="com_port" value="COM5" style="width:100px;">
        </div>
        <div>
          <label>Baud</label>
          <input id="baud" value="921600" style="width:100px;">
        </div>
        <button class="secondary" onclick="pingFpga()">Ping</button>
        <button class="secondary" onclick="loadWeights()">Load DDR2 Weights</button>
      </div>
    </div>
    <div id="status-bar" class="meta"></div>
  </div>

  <div class="card">
    <label>English Input (max 32 tokens)</label>
    <textarea id="src_text" placeholder="Type a short English sentence, e.g.: Hello, how are you?"></textarea>
    <div class="row" style="margin-top:12px; justify-content:space-between;">
      <button id="btn_tr" onclick="translateText()">Translate</button>
      <span id="latency_pill" class="pill ok" style="display:none;"></span>
    </div>
  </div>

  <div class="card">
    <label>Translation Output</label>
    <div id="out_text" class="out-box">Ready.</div>
    <div id="tok_meta" class="meta"></div>
  </div>
</div>

<script>
function toggleFpgaOpts() {
  const b = document.getElementById('backend').value;
  document.getElementById('fpga-opts').style.display = (b === 'fpga') ? 'flex' : 'none';
}

async function api(path, body) {
  const res = await fetch(path, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined
  });
  return await res.json();
}

async function refreshStatus() {
  const s = await api('/api/status');
  const bar = document.getElementById('status-bar');
  bar.innerHTML =
    `<span>Model: <b class="${s.has_model ? 'ok' : 'warn'} pill">${s.has_model ? 'weights_ddr2.bin loaded' : 'Not exported'}</b></span>` +
    `<span>Tokenizer: <b class="${s.has_spm ? 'ok' : 'warn'} pill">${s.has_spm ? 'SentencePiece 4k' : 'Fallback byte-IDs'}</b></span>` +
    `<span>UART: <b>${s.ports.length ? s.ports.join(', ') : 'No COM ports detected'}</b></span>`;
}

async function pingFpga() {
  const r = await api('/api/ping', {
    port: document.getElementById('com_port').value,
    baud: parseInt(document.getElementById('baud').value)
  });
  alert(r.ok ? `FPGA Online! Status=${r.status}` : `Error: ${r.error}`);
}

async function loadWeights() {
  const out = document.getElementById('out_text');
  out.textContent = 'Streaming weights to DDR2 over UART...';
  const r = await api('/api/load_weights', {
    port: document.getElementById('com_port').value,
    baud: parseInt(document.getElementById('baud').value),
    bank: parseInt(document.getElementById('bank').value)
  });
  out.textContent = r.ok ? `Weights loaded in ${r.seconds.toFixed(2)} s` : `Load failed: ${r.error}`;
}

async function translateText() {
  const btn = document.getElementById('btn_tr');
  const out = document.getElementById('out_text');
  const pill = document.getElementById('latency_pill');
  const meta = document.getElementById('tok_meta');
  btn.disabled = true;
  out.textContent = 'Translating...';
  try {
    const r = await api('/api/translate', {
      text: document.getElementById('src_text').value,
      backend: document.getElementById('backend').value,
      bank: parseInt(document.getElementById('bank').value),
      port: document.getElementById('com_port').value,
      baud: parseInt(document.getElementById('baud').value)
    });
    if (!r.ok) {
      out.textContent = 'Error: ' + r.error;
      pill.style.display = 'none';
    } else {
      out.textContent = r.translation;
      pill.style.display = 'inline-block';
      pill.textContent = `${r.latency_ms.toFixed(1)} ms (${r.out_tokens.length} tokens)`;
      meta.textContent = `Src IDs: [${r.src_tokens.join(', ')}]  |  Out IDs: [${r.out_tokens.join(', ')}]`;
    }
  } finally {
    btn.disabled = false;
  }
}

refreshStatus();
</script>
</body>
</html>
"""


class WebHandler(BaseHTTPRequestHandler):
    def _send_json(self, obj: dict, code: int = 200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self):
        if self.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            ports = [p.device for p in serial.tools.list_ports.comports()] if serial else []
            self._send_json({
                "has_model": APP_STATE.engine is not None,
                "has_spm": APP_STATE.sp is not None,
                "ports": ports,
            })
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path == "/api/ping":
                if not serial or not fpga:
                    raise RuntimeError("pyserial is not installed")
                with serial.Serial(body["port"], int(body["baud"]), timeout=1.0) as ser:
                    st = fpga.cmd_ping(ser)
                self._send_json({"ok": True, "status": st})

            elif self.path == "/api/load_weights":
                if not serial or not fpga:
                    raise RuntimeError("pyserial is not installed")
                bin_path = APP_STATE.export_dir / "weights_ddr2.bin"
                t0 = time.perf_counter()
                with serial.Serial(body["port"], int(body["baud"]), timeout=1.0) as ser:
                    fpga.cmd_load_weights(ser, bin_path, bank_id=int(body.get("bank", 0)))
                self._send_json({"ok": True, "seconds": time.perf_counter() - t0})

            elif self.path == "/api/translate":
                text = body.get("text", "").strip()
                if not text:
                    raise ValueError("Input text is empty")
                bank = int(body.get("bank", 0))
                src_ids = APP_STATE.encode_text(text, bank)
                backend = body.get("backend", "cpu")

                if backend == "fpga":
                    if not serial or not fpga:
                        raise RuntimeError("pyserial is not installed")
                    with serial.Serial(body["port"], int(body["baud"]), timeout=1.0) as ser:
                        ser.write(fpga.build_frame(fpga.CMD_SET_BANK, bytes([bank])))
                        fpga.read_frame(ser)
                        out_ids, lat_ms = fpga.cmd_translate(ser, src_ids)
                else:
                    if APP_STATE.engine is None:
                        raise RuntimeError("No exported model found in export/")
                    t0 = time.perf_counter()
                    out_ids = APP_STATE.engine.greedy_decode(src_ids)
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                self._send_json({
                    "ok": True,
                    "src_tokens": src_ids,
                    "out_tokens": out_ids,
                    "translation": APP_STATE.decode_tokens(out_ids),
                    "latency_ms": lat_ms,
                })
            else:
                self._send_json({"ok": False, "error": "Unknown endpoint"}, 404)
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, 200)

    def log_message(self, fmt, *args):
        pass  # Keep console clean


def main():
    global APP_STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--export-dir", type=Path, default=ROOT_DIR / "export")
    ap.add_argument("--spm", type=Path, default=ROOT_DIR / "data" / "spm_en_hi.model")
    args = ap.parse_args()

    APP_STATE = AppState(args.export_dir, args.spm)
    srv = ThreadingHTTPServer((args.host, args.port), WebHandler)
    print(f"Web UI running at http://{args.host}:{args.port} (Ctrl+C to stop)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
