"""A small local page for trying Caramel. Python standard library only.

usage: python tools/web.py [path/to/caramel] [port]
"""
import json, subprocess, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "target/cuda/release/caramel").resolve()
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 7870
LOCK = threading.Lock()  # one generation at a time
PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Caramel</title><style>
:root{color-scheme:light dark}body{font:16px/1.5 system-ui;max-width:42rem;margin:3rem auto;padding:0 1rem}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:.6rem}
.row{display:flex;flex-wrap:wrap;gap:1rem;margin:1rem 0;align-items:end}label{display:grid;font-size:.85rem}
select,input,button{font:inherit;padding:.35rem .6rem}input{width:6rem}audio{width:100%}
article{margin:1.2rem 0}article p{margin:0 0 .3rem}small{opacity:.7}</style>
<h1>Caramel</h1><form id=f><textarea name=text rows=4 aria-label="Text to speak" required>Hey, um... I'm Caramel. This is actually my voice.</textarea>
<div class=row><label>Voice<select name=voice><option value=caramel-2-female>Female<option value=caramel-2-male>Male</select></label>
<label>Tone<select name=tone><option>normal<option>thinking<option>happy<option>excited<option>serious<option>shout</select></label>
<label>Takes<select name=best_of><option>1<option>2<option>3<option selected>4</select></label>
<label>Seed<input name=seed type=number min=0 value=697></label><button id=b>Speak</button></div></form>
<small>Pauses: &lt;p:200&gt; &lt;p:500&gt; &lt;p:900&gt;. One to three sentences work best. Change the seed for a different read.</small>
<p id=s role=status></p><div id=o></div><script>
f.onsubmit=async e=>{e.preventDefault();b.disabled=true;s.textContent='Generating...';const d=Object.fromEntries(new FormData(f)),t=Date.now();
try{const r=await fetch('/speak',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
if(!r.ok)throw Error(await r.text());const u=URL.createObjectURL(await r.blob()),a=document.createElement('article'),p=document.createElement('p'),m=document.createElement('small'),v=document.createElement('audio');
p.textContent=d.text;m.textContent=`${d.voice}, ${d.tone}, seed ${d.seed}`;v.controls=true;v.src=u;a.append(p,v,m);o.prepend(a);
s.textContent=`Done in ${((Date.now()-t)/1000).toFixed(1)}s`;v.play().catch(()=>{})}catch(x){s.textContent=x.message}b.disabled=false}</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.encode())
        else:
            self.reply(404, "text/plain", b"not found")

    def do_POST(self):
        # The JSON type and host checks keep other websites from driving this page.
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if self.path != "/speak" or host not in ("127.0.0.1", "localhost") or self.headers.get("Content-Type") != "application/json":
            return self.reply(403, "text/plain", b"forbidden")
        try:
            d = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 100_000)))
            with LOCK, tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "out.wav"
                run = subprocess.run(
                    [BIN, "--model-dir", ROOT / "weights", "--voice", str(d["voice"]), "--tone", str(d["tone"]),
                     "--best-of", str(d["best_of"]), "--seed", str(d["seed"]), "-o", wav, "--", str(d["text"])],
                    capture_output=True, text=True, cwd=ROOT, stdin=subprocess.DEVNULL)
                print(run.stderr, run.stdout, flush=True)
                if run.returncode:
                    return self.reply(500, "text/plain; charset=utf-8", run.stderr[-600:].encode())
                audio = wav.read_bytes()
            self.reply(200, "audio/wav", audio)
        except (KeyError, TypeError, ValueError) as e:
            self.reply(400, "text/plain", f"bad request: {e}".encode())


print(f"http://127.0.0.1:{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
