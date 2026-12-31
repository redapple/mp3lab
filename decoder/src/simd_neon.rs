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
#[inline(always)]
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

/// 8 lines from 4 pairs of a table with linbits, without their gains. From its last bit, a tail
/// holds the sign of y, its linbits, the sign of x and its linbits, each only if there is one.
///
/// # Safety
/// 4 entries must be readable at `pairs` and `tails`, and 15 + 2^`linbits` floats at `pow43`.
#[inline(always)]
pub unsafe fn four_pairs(pairs: *const u16, tails: *const u32, linbits: u32, pow43: *const f32) -> [V; 2] {
    unsafe {
        let (one, m15) = (vdupq_n_u32(1), vdupq_n_u32(15));
        let mask = vdupq_n_u32((1 << linbits) - 1);
        let right = |v, by| vshlq_u32(v, vnegq_s32(vreinterpretq_s32_u32(by)));
        let v = vmovl_u16(vld1_u16(pairs));
        let t = vld1q_u32(tails);
        let x = vandq_u32(vshrq_n_u32::<6>(v), m15);
        let y = vandq_u32(vshrq_n_u32::<10>(v), m15);
        let (nx, ny) = (vminq_u32(x, one), vminq_u32(y, one));
        let (bx, by) = (vceqq_u32(x, m15), vceqq_u32(y, m15));
        let sy = vandq_u32(t, ny);
        let t = right(t, ny);
        let y = vaddq_u32(y, vandq_u32(vandq_u32(t, mask), by));
        let t = right(t, vandq_u32(by, vdupq_n_u32(linbits)));
        let sx = vandq_u32(t, nx);
        let t = right(t, nx);
        let x = vaddq_u32(x, vandq_u32(vandq_u32(t, mask), bx));
        // in the order of the lines
        let signs = [vzip1q_u32(sx, sy), vzip2q_u32(sx, sy)];
        let at = [vzip1q_u32(x, y), vzip2q_u32(x, y)];
        std::array::from_fn(|i| {
            let d = vreinterpretq_u64_u32(at[i]);
            let (a, b) = (vgetq_lane_u64::<0>(d), vgetq_lane_u64::<1>(d));
            let f = vld1q_lane_f32::<0>(pow43.add(a as u32 as usize), vdupq_n_f32(0.0));
            let f = vld1q_lane_f32::<1>(pow43.add((a >> 32) as usize), f);
            let f = vld1q_lane_f32::<2>(pow43.add(b as u32 as usize), f);
            let f = vld1q_lane_f32::<3>(pow43.add((b >> 32) as usize), f);
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(f), vshlq_n_u32::<31>(signs[i])))
        })
    }
}
