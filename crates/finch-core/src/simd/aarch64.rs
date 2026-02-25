//! AArch64 NEON SIMD implementations

pub mod neon {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::*;

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn l2_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut sum = vdupq_n_f32(0.0);
        let chunks = n / 4;
        for i in 0..chunks {
            let va = vld1q_f32(a.as_ptr().add(i * 4));
            let vb = vld1q_f32(b.as_ptr().add(i * 4));
            let diff = vsubq_f32(va, vb);
            sum = vfmaq_f32(sum, diff, diff);
        }
        let mut result = vaddvq_f32(sum);
        for i in (chunks * 4)..n {
            let d = a[i] - b[i];
            result += d * d;
        }
        result
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn ip_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut sum = vdupq_n_f32(0.0);
        let chunks = n / 4;
        for i in 0..chunks {
            let va = vld1q_f32(a.as_ptr().add(i * 4));
            let vb = vld1q_f32(b.as_ptr().add(i * 4));
            sum = vfmaq_f32(sum, va, vb);
        }
        let mut result = vaddvq_f32(sum);
        for i in (chunks * 4)..n {
            result += a[i] * b[i];
        }
        result
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut vdot = vdupq_n_f32(0.0);
        let mut vnorm_a = vdupq_n_f32(0.0);
        let mut vnorm_b = vdupq_n_f32(0.0);
        let chunks = n / 4;
        for i in 0..chunks {
            let va = vld1q_f32(a.as_ptr().add(i * 4));
            let vb = vld1q_f32(b.as_ptr().add(i * 4));
            vdot = vfmaq_f32(vdot, va, vb);
            vnorm_a = vfmaq_f32(vnorm_a, va, va);
            vnorm_b = vfmaq_f32(vnorm_b, vb, vb);
        }
        let mut dot = vaddvq_f32(vdot);
        let mut norm_a = vaddvq_f32(vnorm_a);
        let mut norm_b = vaddvq_f32(vnorm_b);
        for i in (chunks * 4)..n {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        let denom = (norm_a * norm_b).sqrt();
        if denom < 1e-10 { 0.0 } else { 1.0 - (dot / denom) }
    }
}
