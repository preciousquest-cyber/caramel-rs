"""Dump reference values from the original MLX caramel.py for the Rust parity tests.

usage: python tools/make_fixtures.py path/to/upstream/caramel.py weights/ tests-data/
Needs: mlx (mlx[cpu] is fine), numpy, scipy, soundfile, pyloudnorm, tokenizers, safetensors.
The original runs in bf16; here it is patched to f32 so rounding doesn't hide real differences.
"""
import json, sys, types
from pathlib import Path
import numpy as np

src_path, weights, out = map(Path, sys.argv[1:4])
src = src_path.read_text().replace("mx.bfloat16", "mx.float32")
line = "        if score > best_score:"
assert src.count(line) == 1
src = src.replace(line, "        SCORES.append(score)\n" + line)
ref = types.ModuleType("ref"); ref.__file__ = str(src_path.resolve()); ref.SCORES = []
sys.modules["ref"] = ref
exec(compile(src, str(src_path), "exec"), ref.__dict__)
import mlx.core as mx
from safetensors.numpy import save_file

out.mkdir(parents=True, exist_ok=True)
F = {}
def put(k, v): F[k] = np.ascontiguousarray(np.array(v, dtype=np.float32))

TEXT, VOICE, STYLE, STEPS, SEED = "Wait, <p:200> hold on... you got it?", "caramel-2-female", "happy", 8, 697
eng = ref.CaramelEngine(weights)
m = eng.model

toks = ["Hello there.", " a  b\n<p:500>c <p:900>", TEXT, f"({ref.STYLES['serious']})Um, I... I think so<p:200>"]
meta = {"text": TEXT, "voice": VOICE, "style": STYLE, "steps": STEPS,
        "tokens": [[t, eng.tokenizer.encode(t)] for t in toks]}

for sched in ref.SCHEDULES:
    for n in (7, 16, 60):
        t, w, zero = ref._guidance_schedule(n, sched)
        put(f"sched.{sched}.{n}.t", t); put(f"sched.{sched}.{n}.w", w); put(f"sched.{sched}.{n}.zero", [zero])

lm_h, res_h, *_ , cap, _ = eng._prepare_prefix(TEXT, VOICE, STYLE, "cosine125_180")
put("prefix.lm_h", lm_h); put("prefix.res_h", res_h); meta["cap"] = cap
put("time_table", eng._get_schedule(STEPS)[2])
mx.random.seed(SEED)
put("noise", mx.random.normal((cap, 1, 4, 64), dtype=mx.float32))
seq = list(eng._patches(TEXT, VOICE, SEED, STEPS, STYLE, "cosine125_180"))
lat = mx.concatenate(seq, axis=1); put("latents", lat); meta["patches"] = len(seq); meta["capped"] = len(seq) == cap
print("patches", len(seq), "cap", cap, flush=True)
wav = eng.vocoder.decode(lat); put("wav", wav)
state = {}; put("wav_stream", np.concatenate([eng.vocoder.decode(lat[:, i:i + 8], state) for i in range(0, lat.shape[1], 8)]))

rng = np.random.default_rng(0)
latn = np.array(lat)
cands = [(latn, wav, True),
         (latn + rng.normal(0, .3, latn.shape).astype(np.float32), wav + rng.normal(0, .02, wav.shape).astype(np.float32), True),
         (latn[:, :-8], wav[:-15360], False)]
vec = eng.voices[VOICE]["vec"]
meta["best"] = int(ref._score_candidates(cands, vec)); meta["scores"] = [float(s) for s in ref.SCORES]
for i, (l, w, _) in enumerate(cands): put(f"cand{i}.lat", l); put(f"cand{i}.wav", w)
put("mastered_ffmpeg", ref._master_audio(wav))
ref.shutil = types.SimpleNamespace(which=lambda _: None)
ref.Path = lambda p: Path("/nonexistent")  # also hide the homebrew fallback
put("mastered_plain", ref._master_audio(wav)); put("mastered_quiet", ref._master_audio(wav * 0.02))
loud = wav.copy(); loud[::9000] = 0.99; put("spiky", loud); put("mastered_spiky", ref._master_audio(loud))

save_file(F, out / "reference.safetensors")
(out / "reference.json").write_text(json.dumps(meta, indent=1))
ref.sf.write(str(out / "reference.wav"), F["mastered_ffmpeg"], 48000, subtype="PCM_24")
print("best", meta["best"], meta["scores"], "secs", len(wav) / 48000)
