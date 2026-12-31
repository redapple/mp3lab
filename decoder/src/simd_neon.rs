//! The 4-lane vectors of `dsp`: NEON, which every 64-bit ARM CPU has.

use std::arch::aarch64::*;

pub type V = float32x4_t;
pub const LANES: usize = 4;

#[inline(always)]
pub fn add(a: V, b: V) -> V { unsafe { vaddq_f32(a, b) } }
#[inline(always)]
pub fn sub(a: V, b: V) -> V { unsafe { vsubq_f32(a, b) } }
#[inline(always)]
pub fn mul(a: V, b: V) -> V { unsafe { vmulq_f32(a, b) } }
/// a * b + c
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V { unsafe { vfmaq_f32(c, a, b) } }
/// c - a * b
#[inline(always)]
pub fn fnma(a: V, b: V, c: V) -> V { unsafe { vfmsq_f32(c, a, b) } }
#[inline(always)]
pub fn set(x: f32) -> V { unsafe { vdupq_n_f32(x) } }
#[inline(always)]
pub fn zero() -> V { set(0.0) }
#[inline(always)]
pub fn neg(a: V) -> V { unsafe { vnegq_f32(a) } }
pub fn lanes(f: impl Fn(usize) -> f32) -> V {
    let a: [f32; LANES] = std::array::from_fn(f);
    unsafe { vld1q_f32(a.as_ptr()) }
}

/// `b` where `mask` is all ones, else `a`.
#[inline(always)]
pub fn blend(a: V, b: V, mask: V) -> V { unsafe { vbslq_f32(vreinterpretq_u32_f32(mask), b, a) } }

/// Moves every lane to the next granule; the first ones come from the last group.
#[inline(always)]
pub fn shift<const CH: usize>(cur: V, prev: V) -> V {
    unsafe {
        if CH == 2 {
            vextq_f32(prev, cur, 2) // p2 p3 c0 c1
        } else {
            vextq_f32(prev, cur, 3) // p3 c0 c1 c2
        }
    }
}

#[inline(always)]
pub fn transpose(r: [V; 4]) -> [V; 4] {
    unsafe {
        let a0 = vreinterpretq_f64_f32(vtrn1q_f32(r[0], r[1]));
        let a1 = vreinterpretq_f64_f32(vtrn2q_f32(r[0], r[1]));
        let a2 = vreinterpretq_f64_f32(vtrn1q_f32(r[2], r[3]));
        let a3 = vreinterpretq_f64_f32(vtrn2q_f32(r[2], r[3]));
        [vtrn1q_f64(a0, a2), vtrn1q_f64(a1, a3), vtrn2q_f64(a0, a2), vtrn2q_f64(a1, a3)].map(|v| vreinterpretq_f32_f64(v))
    }
}

#[inline(always)]
pub unsafe fn load(p: *const f32) -> V { unsafe { vld1q_f32(p) } }
#[inline(always)]
pub unsafe fn store(p: *mut f32, v: V) { unsafe { vst1q_f32(p, v) } }

/// Two pairs of lines.
#[inline(always)]
pub fn two_pairs(a: &[f32; 2], b: &[f32; 2]) -> V {
    unsafe { vcombine_f32(vld1_f32(a.as_ptr()), vld1_f32(b.as_ptr())) }
}

/// The 4 lines of a quad from its table entry and their gains: which are not 0 in bits 6 to 9,
/// their signs in 10 to 13.
#[inline(always)]
pub fn quad(entry: u16, gains: V) -> V {
    const BITS: [u32; 4] = [1 << 6, 1 << 7, 1 << 8, 1 << 9];
    const TO_SIGN: [i32; 4] = [21, 20, 19, 18];
    unsafe {
        let v = vdupq_n_u32(entry as u32);
        let mag = vtstq_u32(v, vld1q_u32(BITS.as_ptr()));
        let sign = vandq_u32(vshlq_u32(v, vld1q_s32(TO_SIGN.as_ptr())), vdupq_n_u32(1 << 31));
        vreinterpretq_f32_u32(vandq_u32(veorq_u32(vreinterpretq_u32_f32(gains), sign), mag))
    }
}
