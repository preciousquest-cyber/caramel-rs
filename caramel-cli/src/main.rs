//! `caramel "text"`: Caramel-2 text to speech.

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device};
use caramel_engine::{output_path, save_wav, Engine, Options, SCHEDULES, TONES, VOICES};
use clap::{builder::PossibleValuesParser, Parser, ValueEnum};
use std::{io::Write, path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(name = "caramel", version, about = "Caramel-2 text to speech")]
struct Args {
    /// Text to speak. Supports natural punctuation, um/uh, and <p:200>, <p:500>, <p:900> pauses
    text: String,
    #[arg(short, long, default_value = VOICES[0], value_parser = PossibleValuesParser::new(VOICES))]
    voice: String,
    /// Delivery tone
    #[arg(long, default_value = "normal", value_parser = PossibleValuesParser::new(TONES.map(|t| t.0)))]
    tone: String,
    /// Guidance schedule
    #[arg(long, default_value = "cosine125_180", value_parser = PossibleValuesParser::new(SCHEDULES.map(|s| s.0)))]
    schedule: String,
    /// Output file. A bare name is saved in generations/
    #[arg(short, long)]
    output: Option<PathBuf>,
    #[arg(long, default_value_t = 697)]
    seed: u64,
    /// Flow steps; 10 is faster
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u64).range(2..=200))]
    steps: u64,
    /// Takes to generate, keeping the cleanest
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u64).range(1..=4))]
    best_of: u64,
    /// Folder with the model files
    #[arg(long, default_value = "weights")]
    model_dir: PathBuf,
    /// auto uses the GPU if this build supports it and one is present
    #[arg(long, value_enum, default_value_t = Dev::Auto)]
    device: Dev,
    /// Number type. Defaults to bf16 on a GPU and f32 on the CPU
    #[arg(long, value_enum)]
    dtype: Option<Dt>,
    /// Write raw 48 kHz mono f32 audio to stdout as it's made (one take, no mastering)
    #[arg(long, conflicts_with = "output")]
    stream: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Dev {
    Auto,
    Cuda,
    Metal,
    Cpu,
}

#[derive(Clone, Copy, ValueEnum)]
enum Dt {
    F32,
    Bf16,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(!args.text.trim().is_empty(), "there is no text to speak");
    ensure!(
        args.model_dir.join("model.safetensors").exists(),
        "the model isn't in {}. Get it with ./download_model.sh",
        args.model_dir.display()
    );
    let device = match args.device {
        Dev::Cpu => Device::Cpu,
        Dev::Cuda => Device::new_cuda(0).context("opening the NVIDIA GPU (was this built with --features cuda?)")?,
        Dev::Metal => Device::new_metal(0).context("opening the Apple GPU (was this built with --features metal?)")?,
        Dev::Auto => Device::new_cuda(0).or_else(|_| Device::new_metal(0)).unwrap_or(Device::Cpu),
    };
    let dtype = match args.dtype {
        Some(Dt::F32) => DType::F32,
        Some(Dt::Bf16) => DType::BF16,
        None if device.is_cpu() => DType::F32,
        None => DType::BF16,
    };
    let opts = Options {
        voice: args.voice,
        tone: args.tone,
        schedule: args.schedule,
        seed: args.seed,
        steps: args.steps as usize,
        best_of: args.best_of as usize,
    };

    let t = Instant::now();
    let hint = "loading the model (if the GPU is out of memory, free some or use --device cpu)";
    let engine = Engine::load(&args.model_dir, &device, dtype).context(hint)?;
    eprintln!("Loaded on {:?} in {:.1}s", device.location(), t.elapsed().as_secs_f32());

    let t = Instant::now();
    if args.stream {
        let mut out = std::io::stdout().lock();
        let mut first = true;
        return engine.stream(&args.text, &opts, |audio| {
            if std::mem::take(&mut first) {
                eprintln!("First audio after {:.2}s", t.elapsed().as_secs_f32());
            }
            let bytes: Vec<u8> = audio.iter().flat_map(|s| s.to_le_bytes()).collect();
            // A player that exits early just ends the stream.
            Ok(out.write_all(&bytes).and_then(|()| out.flush()).is_ok())
        });
    }
    let speech = engine.generate(&args.text, &opts)?;
    let path = output_path(args.output.as_deref(), &opts.voice);
    save_wav(&path, &speech.samples, speech.sample_rate)?;
    if !speech.stopped {
        eprintln!("Warning: the speech hit the length limit and may be cut off. Try another --seed.");
    }
    let secs = speech.samples.len() as f32 / speech.sample_rate as f32;
    println!("Saved {} ({secs:.2}s audio in {:.2}s)", path.display(), t.elapsed().as_secs_f32());
    Ok(())
}
