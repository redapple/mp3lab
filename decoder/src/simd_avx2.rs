//! The 8-lane vectors of `dsp`: AVX2 and FMA.

use std::arch::x86_64::*;

pub type V = __m256;
pub const LANES: usize = 8;

#[inline(always)]
pub fn add(a: V, b: V) -> V { unsafe { _mm256_add_ps(a, b) } }
#[inline(always)]
pub fn sub(a: V, b: V) -> V { unsafe { _mm256_sub_ps(a, b) } }
#[inline(always)]
pub fn mul(a: V, b: V) -> V { unsafe { _mm256_mul_ps(a, b) } }
/// a * b + c
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V { unsafe { _mm256_fmadd_ps(a, b, c) } }
/// c - a * b
#[inline(always)]
pub fn fnma(a: V, b: V, c: V) -> V { unsafe { _mm256_fnmadd_ps(a, b, c) } }
#[inline(always)]
pub fn set(x: f32) -> V { unsafe { _mm256_set1_ps(x) } }
#[inline(always)]
pub fn zero() -> V { unsafe { _mm256_setzero_ps() } }
#[inline(always)]
pub fn neg(a: V) -> V { unsafe { _mm256_xor_ps(a, _mm256_set1_ps(-0.0)) } }
#[inline(always)]
pub fn lanes(f: impl Fn(usize) -> f32) -> V {
    let a: [f32; LANES] = std::array::from_fn(f);
    unsafe { _mm256_loadu_ps(a.as_ptr()) }
}

/// `b` where `mask` is all ones, else `a`.
#[inline(always)]
pub fn blend(a: V, b: V, mask: V) -> V { unsafe { _mm256_blendv_ps(a, b, mask) } }

/// Moves every lane to the next granule; the first ones come from the last group.
#[inline(always)]
pub fn shift<const CH: usize>(cur: V, prev: V) -> V {
    unsafe {
        let t = _mm256_castps_si256(_mm256_permute2f128_ps(prev, cur, 0x21));
        let c = _mm256_castps_si256(cur);
        _mm256_castsi256_ps(if CH == 2 { _mm256_alignr_epi8(c, t, 8) } else { _mm256_alignr_epi8(c, t, 12) })
    }
}

#[inline(always)]
pub fn transpose(r: [V; 8]) -> [V; 8] {
    unsafe {
        let a0 = _mm256_unpacklo_ps(r[0], r[1]);
        let a1 = _mm256_unpackhi_ps(r[0], r[1]);
        let a2 = _mm256_unpacklo_ps(r[2], r[3]);
        let a3 = _mm256_unpackhi_ps(r[2], r[3]);
        let a4 = _mm256_unpacklo_ps(r[4], r[5]);
        let a5 = _mm256_unpackhi_ps(r[4], r[5]);
        let a6 = _mm256_unpacklo_ps(r[6], r[7]);
        let a7 = _mm256_unpackhi_ps(r[6], r[7]);
        let b0 = _mm256_shuffle_ps(a0, a2, 0x44);
        let b1 = _mm256_shuffle_ps(a0, a2, 0xee);
        let b2 = _mm256_shuffle_ps(a1, a3, 0x44);
        let b3 = _mm256_shuffle_ps(a1, a3, 0xee);
        let b4 = _mm256_shuffle_ps(a4, a6, 0x44);
        let b5 = _mm256_shuffle_ps(a4, a6, 0xee);
        let b6 = _mm256_shuffle_ps(a5, a7, 0x44);
        let b7 = _mm256_shuffle_ps(a5, a7, 0xee);
        [
            _mm256_permute2f128_ps(b0, b4, 0x20),
            _mm256_permute2f128_ps(b1, b5, 0x20),
            _mm256_permute2f128_ps(b2, b6, 0x20),
            _mm256_permute2f128_ps(b3, b7, 0x20),
            _mm256_permute2f128_ps(b0, b4, 0x31),
            _mm256_permute2f128_ps(b1, b5, 0x31),
            _mm256_permute2f128_ps(b2, b6, 0x31),
            _mm256_permute2f128_ps(b3, b7, 0x31),
        ]
    }
}

#[inline(always)]
pub unsafe fn load(p: *const f32) -> V { unsafe { _mm256_loadu_ps(p) } }
#[inline(always)]
pub unsafe fn store(p: *mut f32, v: V) { unsafe { _mm256_storeu_ps(p, v) } }
