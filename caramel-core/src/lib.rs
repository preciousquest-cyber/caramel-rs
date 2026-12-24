//! Caramel-2 acoustic model: text and past audio in, audio latents out.

pub mod acoustic;
pub mod config;
pub mod flow;
pub mod nn;
pub mod tokenizer;
pub mod transformer;
pub mod weights;

pub use acoustic::{AcousticModel, State, Voice};
pub use config::ModelConfig;
pub use tokenizer::CaramelTokenizer;
pub use weights::Weights;

/// Candle's `mkl` build references MKL's f16 matrix product, but the MKL release it links doesn't
/// have one. This model never uses f16, so satisfy the linker and fail loudly if that changes.
#[cfg(feature = "mkl")]
#[no_mangle]
pub extern "C" fn hgemm_() {
    eprintln!("f16 matrix products aren't available in the mkl build; use f32");
    std::process::abort();
}
