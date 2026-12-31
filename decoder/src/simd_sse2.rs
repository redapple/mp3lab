//! The 4-lane vectors of `dsp`: SSE2 only, so no FMA.

use std::arch::x86_64::*;

pub type V = __m128;
pub const LANES: usize = 4;

#[inline(always)]
pub fn add(a: V, b: V) -> V { unsafe { _mm_add_ps(a, b) } }
#[inline(always)]
pub fn sub(a: V, b: V) -> V { unsafe { _mm_sub_ps(a, b) } }
#[inline(always)]
pub fn mul(a: V, b: V) -> V { unsafe { _mm_mul_ps(a, b) } }
/// a * b + c
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V { add(mul(a, b), c) }
/// c - a * b
#[inline(always)]
pub fn fnma(a: V, b: V, c: V) -> V { sub(c, mul(a, b)) }
#[inline(always)]
pub fn set(x: f32) -> V { unsafe { _mm_set1_ps(x) } }
#[inline(always)]
pub fn zero() -> V { unsafe { _mm_setzero_ps() } }
#[inline(always)]
pub fn neg(a: V) -> V { unsafe { _mm_xor_ps(a, _mm_set1_ps(-0.0)) } }
#[inline(always)]
pub fn lanes(f: impl Fn(usize) -> f32) -> V {
    let a: [f32; LANES] = std::array::from_fn(f);
    unsafe { _mm_loadu_ps(a.as_ptr()) }
}

/// `b` where `mask` is all ones, else `a`.
#[inline(always)]
pub fn blend(a: V, b: V, mask: V) -> V {
    unsafe { _mm_or_ps(_mm_andnot_ps(mask, a), _mm_and_ps(mask, b)) }
}

/// Moves every lane to the next granule; the first ones come from the last group.
#[inline(always)]
pub fn shift<const CH: usize>(cur: V, prev: V) -> V {
    unsafe {
        if CH == 2 {
            _mm_shuffle_ps(prev, cur, 0x4e) // p2 p3 c0 c1
        } else {
            let t = _mm_shuffle_ps(prev, cur, 0x0f); // p3 p3 c0 c0
            _mm_shuffle_ps(t, cur, 0x98) // p3 c0 c1 c2
        }
    }
}

#[inline(always)]
pub fn transpose(r: [V; 4]) -> [V; 4] {
    unsafe {
        let a0 = _mm_unpacklo_ps(r[0], r[1]);
        let a1 = _mm_unpacklo_ps(r[2], r[3]);
        let a2 = _mm_unpackhi_ps(r[0], r[1]);
        let a3 = _mm_unpackhi_ps(r[2], r[3]);
        [_mm_movelh_ps(a0, a1), _mm_movehl_ps(a1, a0), _mm_movelh_ps(a2, a3), _mm_movehl_ps(a3, a2)]
    }
}

#[inline(always)]
pub unsafe fn load(p: *const f32) -> V { unsafe { _mm_loadu_ps(p) } }
#[inline(always)]
pub unsafe fn store(p: *mut f32, v: V) { unsafe { _mm_storeu_ps(p, v) } }

/// Two pairs of lines.
#[inline(always)]
pub fn two_pairs(a: &[f32; 2], b: &[f32; 2]) -> V {
    unsafe {
        let half = |p: &[f32; 2]| _mm_castsi128_ps(_mm_loadl_epi64(p.as_ptr().cast()));
        _mm_movelh_ps(half(a), half(b))
    }
}

/// The 4 lines of a quad from its table entry and their gains: which are not 0 in bits 6 to 9,
/// their signs in 10 to 13.
#[inline(always)]
pub fn quad(entry: u16, gains: V) -> V {
    unsafe {
        let v = _mm_set1_epi32(entry as i32);
        let is = |bit| _mm_cmpeq_epi32(_mm_and_si128(v, bit), bit);
        let mag = is(_mm_setr_epi32(1 << 6, 1 << 7, 1 << 8, 1 << 9));
        let sign = _mm_and_si128(is(_mm_setr_epi32(1 << 10, 1 << 11, 1 << 12, 1 << 13)), _mm_set1_epi32(i32::MIN));
        _mm_and_ps(_mm_xor_ps(gains, _mm_castsi128_ps(sign)), _mm_castsi128_ps(mag))
    }
}
