//! Finds attacks, for which short blocks keep the noise from being heard ahead of the sound.

use std::arch::x86_64::*;

/// Parts of a granule: 96 samples, 2.2 ms at 44.1 kHz.
const PARTS: usize = 6;
/// Parts kept of the granule before.
const PAST: usize = 4;
/// Mean change in the slope of the samples, in steps of 16 bits, below which nothing counts.
const QUIET: u32 = 6;

pub struct Attacks {
    /// the last 2 samples of each channel
    last: [i16; 4],
    past: [u32; PAST],
}

impl Attacks {
    pub fn new() -> Attacks { Attacks { last: [0; 4], past: [0; PAST] } }

    /// Whether these samples of both channels, one granule, rise by a factor of `jump`.
    #[inline(never)]
    pub fn find(&mut self, s: &[i16; 1152], jump: f32) -> bool {
        let mut level = [0u32; PAST + PARTS];
        level[..PAST].copy_from_slice(&self.past);
        // SAFETY: built for AVX2; all loads are within `s` or `first`.
        unsafe { self.levels(s, &mut level[PAST..]) };
        self.past.copy_from_slice(&level[PARTS..]);
        self.last.copy_from_slice(&s[1148..]);
        let mut found = false;
        for i in PAST..PAST + PARTS {
            // without the part just before, where the attack may have begun
            let before = (level[i - 2] + level[i - 3] + level[i - 4]) as f32 * (1.0 / 3.0);
            found |= (level[i] as f32 > jump * before) & (level[i] > QUIET * 192);
        }
        found
    }

    /// Sum of |x[i] - 2 x[i - 1] + x[i - 2]| for each part: this rises with the square of the
    /// frequency, so that the bass does not hide what comes over it.
    #[inline(always)]
    unsafe fn levels(&self, s: &[i16; 1152], level: &mut [u32]) {
        unsafe {
            let sum = |p: *const i16| {
                let (a, b, c) = (_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.sub(2).cast()), _mm256_loadu_si256(p.sub(4).cast()));
                let d = _mm256_subs_epi16(_mm256_subs_epi16(a, b), _mm256_subs_epi16(b, c));
                _mm256_madd_epi16(_mm256_abs_epi16(_mm256_max_epi16(d, _mm256_set1_epi16(-32767))), _mm256_set1_epi16(1))
            };
            let mut first = [0i16; 20];
            first[..4].copy_from_slice(&self.last);
            first[4..].copy_from_slice(&s[..16]);
            let mut v = sum(first.as_ptr().add(4));
            for (k, level) in level.iter_mut().enumerate() {
                for i in (k == 0) as usize..12 { v = _mm256_add_epi32(v, sum(s.as_ptr().add(192 * k + 16 * i))); }
                let t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                let t = _mm_add_epi32(t, _mm_shuffle_epi32::<0x4e>(t));
                *level = _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32::<0xb1>(t))) as u32;
                v = _mm256_setzero_si256();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_attacks() {
        let mut seed = 5u32;
        let mut noise = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 16) as i16 };
        let pcm: Vec<i16> = (0..3 * 1152).map(|i| {
            let n = noise();
            if i < 1152 + 700 { n >> 7 } else if i % 7 == 0 { n } else { n >> 1 }
        }).collect();
        let mut a = Attacks::new();
        for g in 0..3 {
            let s: &[i16; 1152] = pcm[1152 * g..][..1152].try_into().unwrap();
            let mut got = [0; PARTS];
            unsafe { a.levels(s, &mut got) };
            let sat = |v: i32| v.clamp(-32768, 32767);
            let x = |i: isize| if i < 0 { 0 } else { pcm[i as usize] as i32 };
            let want: [u32; PARTS] = std::array::from_fn(|k| (0..192).map(|i| {
                let i = (1152 * g + 192 * k + i) as isize;
                sat(sat(x(i) - x(i - 2)) - sat(x(i - 2) - x(i - 4))).abs().min(32767) as u32
            }).sum());
            assert_eq!(got, want);
            let found = a.find(s, 4.0);
            if g > 0 { assert_eq!(found, g == 1); }
        }
    }
}
