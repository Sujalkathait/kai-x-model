"""Web UI + API, stdlib only (FastAPI version in docs for production).
GET /            chat page (upload data, ask questions)
POST /api/chat   {"question": "..."} -> {"answer": "..."}
POST /api/data   {"name": "notes.txt", "text": "..."} -> saves to data/
GET /api/health  model info
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kai Model</title><style>
body{font-family:system-ui;margin:0;background:#171512;color:#f2ede4}
main{max-width:720px;margin:auto;padding:20px}
#log div{margin:10px 0;padding:12px;border-radius:12px;background:#221f1a}
#log .me{background:#0f766e;color:#fff;text-align:right}
input,textarea{width:100%;padding:12px;border-radius:10px;border:1px solid #444;background:#221f1a;color:#fff;box-sizing:border-box}
button{background:#0f766e;color:#fff;border:0;padding:12px 20px;border-radius:10px;margin-top:8px}
</style></head><body><main>
<h1>Kai Model</h1><p>Your own small AI, trained from scratch. No pretrained weights.</p>
<div id="log"></div>
<input id="q" placeholder="Ask your model..." onkeydown="if(event.key==='Enter')ask()">
<button onclick="ask()">Ask</button>
<h3>Add training data</h3>
<textarea id="data" rows="4" placeholder="Paste notes / Q&A text, then retrain"></textarea>
<button onclick="saveData()">Save data</button><span id="msg"></span>
<script>
async function ask(){const q=document.getElementById('q').value;if(!q)return;
log.innerHTML+='<div class="me">'+q+'</div>';document.getElementById('q').value='';
const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question:q})});const d=await r.json();
log.innerHTML+='<div>'+(d.answer||d.error)+'</div>';}
async function saveData(){const t=document.getElementById('data').value;
const r=await fetch('/api/data',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({name:'uploaded.txt',text:t})});const d=await r.json();
msg.textContent=' '+d.message;}
</script></main></body></html>"""


def serve(port, load_fn, answer_fn):
    model, tok = load_fn()

    class H(BaseHTTPRequestHandler):
        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/health":
                return self._json({"status": "ok", "params": model.num_params(),
                                   "vocab": tok.vocab_size})
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/chat":
                return self._json({"answer": answer_fn(model, tok, data.get("question", ""))})
            if self.path == "/api/data":
                Path("data").mkdir(exist_ok=True)
                name = Path(data.get("name", "uploaded.txt")).name
                with open(Path("data") / name, "a", encoding="utf-8") as f:
                    f.write("\n" + data.get("text", ""))
                return self._json({"message": f"saved to data/{name}; retrain to learn it"})
            return self._json({"error": "not found"}, 404)

        def log_message(self, *a):
            pass

    print(f"Kai Model UI: http://localhost:{port}")
    HTTPServer(("127.0.0.1", port), H).serve_forever()
