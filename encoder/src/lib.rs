//! Prototype of a fast MP3 encoder: forward transforms, the inner loops of a bit-allocation search,
//! and a minimal encoder with a direct noise shaping instead of a search.
//!
//! The vectors, the short DCTs and the synthesis used by the tests are the decoder's own files.

pub mod analysis;
#[cfg(all(target_arch = "x86_64", not(feature = "sse2")))]
pub mod encode;
pub mod quant;
#[cfg(all(target_arch = "x86_64", not(feature = "sse2")))]
pub mod shape;
#[cfg(all(target_arch = "x86_64", not(feature = "sse2")))]
pub mod attack;
#[allow(dead_code)]
#[path = "../../decoder/src/dsp.rs"]
pub mod dsp;
#[allow(dead_code)]
#[cfg_attr(target_arch = "aarch64", path = "../../decoder/src/simd_neon.rs")]
#[cfg_attr(all(not(target_arch = "aarch64"), feature = "sse2"), path = "../../decoder/src/simd_sse2.rs")]
#[cfg_attr(all(not(target_arch = "aarch64"), not(feature = "sse2")), path = "../../decoder/src/simd_avx2.rs")]
mod simd;
#[allow(dead_code)]
#[path = "../../decoder/src/tables.rs"]
mod tables;
