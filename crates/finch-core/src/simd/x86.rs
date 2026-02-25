//! x86_64 SIMD implementations (AVX2 and SSE4)

pub mod avx2 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// AVX2 L2 squared distance for f32 vectors
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn l2_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut sum = _mm256_setzero_ps();
        let chunks = n / 8;
        for i in 0..chunks {
            let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            let diff = _mm256_sub_ps(va, vb);
            sum = _mm256_fmadd_ps(diff, diff, sum);
        }
        let mut result = hsum256_ps(sum);
        // Handle remainder
        for i in (chunks * 8)..n {
            let d = a[i] - b[i];
            result += d * d;
        }
        result
    }

    /// AVX2 inner product for f32 vectors
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn ip_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut sum = _mm256_setzero_ps();
        let chunks = n / 8;
        for i in 0..chunks {
            let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            sum = _mm256_fmadd_ps(va, vb, sum);
        }
        let mut result = hsum256_ps(sum);
        for i in (chunks * 8)..n {
            result += a[i] * b[i];
        }
        result
    }

    /// AVX2 cosine distance
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut vdot = _mm256_setzero_ps();
        let mut vnorm_a = _mm256_setzero_ps();
        let mut vnorm_b = _mm256_setzero_ps();
        let chunks = n / 8;
        for i in 0..chunks {
            let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            vdot = _mm256_fmadd_ps(va, vb, vdot);
            vnorm_a = _mm256_fmadd_ps(va, va, vnorm_a);
            vnorm_b = _mm256_fmadd_ps(vb, vb, vnorm_b);
        }
        let mut dot = hsum256_ps(vdot);
        let mut norm_a = hsum256_ps(vnorm_a);
        let mut norm_b = hsum256_ps(vnorm_b);
        for i in (chunks * 8)..n {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        let denom = (norm_a * norm_b).sqrt();
        if denom < 1e-10 { 0.0 } else { 1.0 - (dot / denom) }
    }

    /// AVX2 batch L2 (row-major, m rows × dim cols)
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn l2_batch_f32(matrix: &[f32], query: &[f32], m: usize, dim: usize, out: &mut [f32]) {
        for i in 0..m {
            let row = &matrix[i * dim..(i + 1) * dim];
            out[i] = l2_f32(row, query);
        }
    }

    /// AVX2 batch inner product
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn ip_batch_f32(matrix: &[f32], query: &[f32], m: usize, dim: usize, out: &mut [f32]) {
        for i in 0..m {
            let row = &matrix[i * dim..(i + 1) * dim];
            out[i] = ip_f32(row, query);
        }
    }

    /// Horizontal sum of 8 f32 lanes in a __m256 register
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(hi, lo);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let final_sum = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(final_sum)
    }
}

pub mod sse4 {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// SSE4 L2 squared distance
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn l2_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut sum = _mm_setzero_ps();
        let chunks = n / 4;
        for i in 0..chunks {
            let va = _mm_loadu_ps(a.as_ptr().add(i * 4));
            let vb = _mm_loadu_ps(b.as_ptr().add(i * 4));
            let diff = _mm_sub_ps(va, vb);
            sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
        }
        let mut result = hsum128_ps(sum);
        for i in (chunks * 4)..n {
            let d = a[i] - b[i];
            result += d * d;
        }
        result
    }

    /// SSE4 inner product
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn ip_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut sum = _mm_setzero_ps();
        let chunks = n / 4;
        for i in 0..chunks {
            let va = _mm_loadu_ps(a.as_ptr().add(i * 4));
            let vb = _mm_loadu_ps(b.as_ptr().add(i * 4));
            sum = _mm_add_ps(sum, _mm_mul_ps(va, vb));
        }
        let mut result = hsum128_ps(sum);
        for i in (chunks * 4)..n {
            result += a[i] * b[i];
        }
        result
    }

    /// SSE4 cosine distance
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    pub unsafe fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut vdot = _mm_setzero_ps();
        let mut vnorm_a = _mm_setzero_ps();
        let mut vnorm_b = _mm_setzero_ps();
        let chunks = n / 4;
        for i in 0..chunks {
            let va = _mm_loadu_ps(a.as_ptr().add(i * 4));
            let vb = _mm_loadu_ps(b.as_ptr().add(i * 4));
            vdot = _mm_add_ps(vdot, _mm_mul_ps(va, vb));
            vnorm_a = _mm_add_ps(vnorm_a, _mm_mul_ps(va, va));
            vnorm_b = _mm_add_ps(vnorm_b, _mm_mul_ps(vb, vb));
        }
        let mut dot = hsum128_ps(vdot);
        let mut norm_a = hsum128_ps(vnorm_a);
        let mut norm_b = hsum128_ps(vnorm_b);
        for i in (chunks * 4)..n {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        let denom = (norm_a * norm_b).sqrt();
        if denom < 1e-10 { 0.0 } else { 1.0 - (dot / denom) }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    unsafe fn hsum128_ps(v: __m128) -> f32 {
        let shuf = _mm_movehdup_ps(v);
        let sums = _mm_add_ps(v, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let final_sum = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(final_sum)
    }
}
