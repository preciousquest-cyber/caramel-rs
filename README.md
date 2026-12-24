# caramel-rs

An unofficial Rust port of [Caramel-2](https://huggingface.co/naklecha/caramel-2), the 1.1B parameter
text-to-speech model by [Cloudy](https://cloudy.so), built on [Candle](https://github.com/huggingface/candle).
The original runs on Apple Silicon with MLX. This port targets Linux, on the CPU or an NVIDIA GPU.

## Set up

```bash
./download_model.sh                                  # about 2.4 GB, into weights/
cargo build --release -p caramel-cli                 # CPU
cargo build --release -p caramel-cli --features mkl  # CPU without FMA (Intel, before about 2013)
cargo build --release -p caramel-cli --features cuda # NVIDIA GPU, needs the CUDA toolkit
```

`.cargo/config.toml` tells the `cudarc` crate to treat the toolkit as CUDA 13.4, the newest version it knows,
because it refuses to build on 13.5. Change or remove that line for another toolkit version.

Candle's default CPU math only has fast paths for FMA and AVX-512, so older Intel chips need `mkl`, which
downloads Intel's MKL.

A `metal` feature exists for Macs but hasn't been tested.

## Use

```bash
./target/release/caramel "Hey, um... I'm Caramel. This is actually my voice."
./target/release/caramel -v caramel-2-male --tone happy -o hi.wav "Wait, <p:500> you got the apartment?"
./target/release/caramel --stream "Playing as it's made." | ffplay -nodisp -autoexit -f f32le -ar 48000 -
```

Files are saved in `generations/`. By default it makes four takes and keeps the cleanest;
`--best-of 1` and `--steps 10` are faster. See `--help` for every option.

- Keep each line to one to three sentences, and write numbers as words.
- If a line sounds off, try another `--seed`.
- Seeds don't give the same take as the original, because the random number generators differ.
- Mastering uses `ffmpeg` (with libopus) if it's installed, as the original does, and skips that step if not.

From Rust, use `caramel_engine::Engine`: `load` once, then `generate` or `stream`.

## Layout

| crate | what's in it |
| --- | --- |
| `caramel-core` | tokenizer, transformers, flow estimator, weight loading |
| `caramel-vocoder` | latents to 48 kHz audio, whole or streamed |
| `caramel-engine` | prompts, generation loop, take scoring, mastering |
| `caramel-cli` | the `caramel` command |

## Tests

The parity tests compare each stage with values dumped from the original `caramel.py`, running in f32:
tokens, schedules, prompt states, a full generation from the same noise, the vocoder, take scoring and mastering.

```bash
python tools/make_fixtures.py path/to/caramel.py weights tests-data   # needs mlx[cpu] and upstream's requirements
cargo test --release --workspace -- --ignored --nocapture
```

`caramel-engine/tests/gpu.rs` checks the GPU against the CPU in parts that fit in 1 GB of GPU memory.

## Status

- CPU: every stage matches the original in f32, including a full generation (under 0.01% error).
- CUDA: the vocoder, cached transformer and flow estimator each match the CPU (1 to 2% error in bf16).
  Complete runs, judged by a speech recognizer, say the right words. Peak GPU memory was about 3.2 GB in total.
- Speed on an RTX 3060: 4.0 s of audio in 8.6 s with four takes, or 2.6 s in 3.6 s with one. Streaming starts
  after about 0.5 s. Loading takes about 3 s more.
- Speed on a 2012 Xeon E3-1270 v2 with `mkl`: 5.9 s of audio in 80 s (`--best-of 1`, 16 steps).

## Credits

- **[Caramel-2](https://huggingface.co/naklecha/caramel-2)**, by [Cloudy](https://cloudy.so) and published by naklecha: the
  model, the voices and the original MLX code that this port follows. All the hard work of making it sound human is theirs.
- **VoxCPM2**, by OpenBMB: the model Caramel-2 was distilled from.
- **[Candle](https://github.com/huggingface/candle)** and **[tokenizers](https://github.com/huggingface/tokenizers)**, by
  Hugging Face: the libraries this port runs on.
- **This port**: a project by Shadow. First draft by Kairo, a Hermes agent running Nemotron 3 Ultra. Rewritten, tested and
  finished by Claude (Anthropic).

This project isn't affiliated with or endorsed by any of them.

## License

Apache 2.0. The model and the original code are by Cloudy Softwares Inc.; see [NOTICE](NOTICE), which must be kept.
