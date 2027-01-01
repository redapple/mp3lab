//! What a bit-allocation search does to every line again and again: quantise it with a step size,
//! rebuild it as a decoder would, and measure the error. AVX2 only for now, with a plain version
//! that the tests compare with.
//!
//! With x a line's magnitude and s the step, the quantised value is q = floor((x / s)^(3/4) + 0.4054)
//! and the decoder gives back s q^(4/3).

/// What the standard's example encoder adds before it truncates.
pub const ROUND: f32 = 0.4054;
/// Bands are padded to a multiple of this.
pub const N: usize = 8;
/// Largest quantised value that Layer III can carry: 15 + 13 bits.
pub const QMAX: usize = 8206;

/// A step size, and what multiplies x^(3/4).
#[derive(Clone, Copy, Debug, Default)]
pub struct Step {
    pub size: f32,
    pub inv34: f32,
}

impl Step {
    /// 2^(quarters / 4)
    pub fn new(quarters: i32) -> Step {
        let s = 2f64.powf(quarters as f64 / 4.0);
        Step { size: s as f32, inv34: s.powf(-0.75) as f32 }
    }
}

pub struct Pow43(Box<[f32; QMAX + 2]>);

impl Pow43 {
    pub fn new() -> Pow43 {
        let v: Vec<f32> = (0..QMAX + 2).map(|q| (q as f64).powf(4.0 / 3.0) as f32).collect();
        Pow43(v.into_boxed_slice().try_into().unwrap())
    }
}

/// Sum of the squared errors, one step, by the definition.
pub fn noise_plain(t: &Pow43, x34: &[f32], x: &[f32], s: Step) -> f32 {
    x34.iter().zip(x).map(|(&a, &x)| {
        let q = ((a * s.inv34 + ROUND) as usize).min(QMAX);
        (x - s.size * t.0[q]).powi(2)
    }).sum()
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
pub use avx2::*;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// y = |x|^(3/4). Lengths must be equal multiples of `N`.
    pub fn pow34(x: &[f32], y: &mut [f32]) {
        assert!(x.len() == y.len() && x.len() % N == 0);
        for (x, y) in x.chunks_exact(N).zip(y.chunks_exact_mut(N)) {
            unsafe {
                let x = _mm256_andnot_ps(_mm256_set1_ps(-0.0), _mm256_loadu_ps(x.as_ptr()));
                _mm256_storeu_ps(y.as_mut_ptr(), _mm256_sqrt_ps(_mm256_mul_ps(x, _mm256_sqrt_ps(x))));
            }
        }
    }

    /// Sum of the squared errors for one step; each lane is a line. The slices are padded with
    /// zeros to a multiple of `N`, which add no error.
    #[inline]
    pub fn noise(t: &Pow43, x34: &[f32], x: &[f32], s: Step) -> f32 {
        assert!(x34.len() == x.len() && x.len() % N == 0);
        // SAFETY: the loop stays inside the slices, and the lookups inside the table.
        unsafe {
            let (size, inv) = (_mm256_set1_ps(s.size), _mm256_set1_ps(s.inv34));
            let mut sum = [_mm256_setzero_ps(); 2];
            for i in (0..x.len()).step_by(N) {
                let (a, x) = (_mm256_loadu_ps(x34.as_ptr().add(i)), _mm256_loadu_ps(x.as_ptr().add(i)));
                let q = _mm256_cvttps_epi32(_mm256_fmadd_ps(a, inv, _mm256_set1_ps(ROUND)));
                // unsigned, so that the overflow value of the conversion is limited too
                let q = _mm256_min_epu32(q, _mm256_set1_epi32(QMAX as i32));
                let e = _mm256_fnmadd_ps(size, _mm256_i32gather_ps::<4>(t.0.as_ptr(), q), x);
                sum[i / N % 2] = _mm256_fmadd_ps(e, e, sum[i / N % 2]);
            }
            let s = _mm256_add_ps(sum[0], sum[1]);
            let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod tests {
    use super::*;

    #[test]
    fn matches_the_definition() {
        let t = Pow43::new();
        let mut seed = 5u32;
        let mut r = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed as f32 / 4294967296.0 };
        let mut worst = 0f64;
        for round in 0..20000 {
            let n = [4usize, 6, 8, 10, 16, 34, 76, 158][round % 8];
            let pad = n.next_multiple_of(N);
            let level = 10f32.powf(r() * 4.5);
            let mut x = vec![0f32; pad];
            for v in &mut x[..n] { *v = level * r() * r(); }
            let mut x34 = vec![0f32; pad];
            pow34(&x, &mut x34);
            for (a, b) in x.iter().zip(&x34) { assert!(((*a as f64).powf(0.75) - *b as f64).abs() <= 3e-7 * *b as f64); }
            // from the largest value a file can hold to everything 0
            let quarters = (4.0 * (level / 150000.0).log2()).ceil() as i32 + (r() * 90.0) as i32;
            let s = Step::new(quarters);
            // Where a line falls on a rounding boundary to within a float's precision, either
            // value will do.
            let (mut lo, mut hi, mut energy) = (0f64, 0f64, 0f64);
            for &x in &x {
                let (x, size) = (x as f64, 2f64.powf(quarters as f64 / 4.0));
                let y = (x / size).powf(0.75) + 0.4054;
                let e = [y * (1.0 - 5e-7), y * (1.0 + 5e-7)].map(|y| (x - size * y.floor().min(QMAX as f64).powf(4.0 / 3.0)).powi(2));
                lo += e[0].min(e[1]);
                hi += e[0].max(e[1]);
                energy += x * x;
            }
            for got in [noise(&t, &x34, &x, s), noise_plain(&t, &x34, &x, s)] {
                let got = got as f64;
                let e = ((got - hi) / hi).max((lo - got) / lo);
                if lo > energy * 1e-7 { worst = worst.max(e); }
                assert!(got >= lo * 0.9999 - energy * 1e-10 && got <= hi * 1.0001 + energy * 1e-10, "{got} {lo} {hi} {n} {s:?}");
            }
        }
        println!("largest relative difference {worst:e}");
    }
}
