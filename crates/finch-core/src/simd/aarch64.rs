//! AArch64 NEON SIMD implementations

pub mod neon {
    #[cfg(target_arch = "aarch64")]
    use std::arch::aarch64::*;

    /// L2 squared distance with 4-accumulator unrolling.
    ///
    /// A single accumulator creates a 4-cycle FMA latency dependency chain.
    /// M2 has 2 FMA execution units per performance core; 4 independent accumulators
    /// keep both units fed and approach theoretical throughput (~8 f32/cycle).
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn l2_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut sum2 = vdupq_n_f32(0.0);
        let mut sum3 = vdupq_n_f32(0.0);

        // 4x unrolled: 16 floats per iteration across 4 independent accumulators.
        let chunks4 = n / 16;
        for i in 0..chunks4 {
            let base = i * 16;
            let d0 = vsubq_f32(vld1q_f32(a_ptr.add(base)), vld1q_f32(b_ptr.add(base)));
            let d1 = vsubq_f32(
                vld1q_f32(a_ptr.add(base + 4)),
                vld1q_f32(b_ptr.add(base + 4)),
            );
            let d2 = vsubq_f32(
                vld1q_f32(a_ptr.add(base + 8)),
                vld1q_f32(b_ptr.add(base + 8)),
            );
            let d3 = vsubq_f32(
                vld1q_f32(a_ptr.add(base + 12)),
                vld1q_f32(b_ptr.add(base + 12)),
            );
            sum0 = vfmaq_f32(sum0, d0, d0);
            sum1 = vfmaq_f32(sum1, d1, d1);
            sum2 = vfmaq_f32(sum2, d2, d2);
            sum3 = vfmaq_f32(sum3, d3, d3);
        }

        // Reduce 4 accumulators, then handle any remaining 4-wide chunks.
        let mut acc = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
        let chunks = n / 4;
        for i in (chunks4 * 4)..chunks {
            let d = vsubq_f32(vld1q_f32(a_ptr.add(i * 4)), vld1q_f32(b_ptr.add(i * 4)));
            acc = vfmaq_f32(acc, d, d);
        }

        let mut result = vaddvq_f32(acc);
        for i in (chunks * 4)..n {
            let d = a[i] - b[i];
            result += d * d;
        }
        result
    }

    /// Inner product with 4-accumulator unrolling.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn ip_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut sum2 = vdupq_n_f32(0.0);
        let mut sum3 = vdupq_n_f32(0.0);

        let chunks4 = n / 16;
        for i in 0..chunks4 {
            let base = i * 16;
            sum0 = vfmaq_f32(sum0, vld1q_f32(a_ptr.add(base)), vld1q_f32(b_ptr.add(base)));
            sum1 = vfmaq_f32(
                sum1,
                vld1q_f32(a_ptr.add(base + 4)),
                vld1q_f32(b_ptr.add(base + 4)),
            );
            sum2 = vfmaq_f32(
                sum2,
                vld1q_f32(a_ptr.add(base + 8)),
                vld1q_f32(b_ptr.add(base + 8)),
            );
            sum3 = vfmaq_f32(
                sum3,
                vld1q_f32(a_ptr.add(base + 12)),
                vld1q_f32(b_ptr.add(base + 12)),
            );
        }

        let mut acc = vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3));
        let chunks = n / 4;
        for i in (chunks4 * 4)..chunks {
            acc = vfmaq_f32(
                acc,
                vld1q_f32(a_ptr.add(i * 4)),
                vld1q_f32(b_ptr.add(i * 4)),
            );
        }

        let mut result = vaddvq_f32(acc);
        for i in (chunks * 4)..n {
            result += a[i] * b[i];
        }
        result
    }

    /// Cosine distance with 2-accumulator unrolling.
    ///
    /// The 3 independent FMA chains (dot, norm_a, norm_b) already break latency
    /// dependencies; unrolling by 2 additionally hides memory latency.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();

        let mut vdot0 = vdupq_n_f32(0.0);
        let mut vdot1 = vdupq_n_f32(0.0);
        let mut vnorm_a0 = vdupq_n_f32(0.0);
        let mut vnorm_a1 = vdupq_n_f32(0.0);
        let mut vnorm_b0 = vdupq_n_f32(0.0);
        let mut vnorm_b1 = vdupq_n_f32(0.0);

        let chunks2 = n / 8;
        for i in 0..chunks2 {
            let base = i * 8;
            let va0 = vld1q_f32(a_ptr.add(base));
            let vb0 = vld1q_f32(b_ptr.add(base));
            let va1 = vld1q_f32(a_ptr.add(base + 4));
            let vb1 = vld1q_f32(b_ptr.add(base + 4));
            vdot0 = vfmaq_f32(vdot0, va0, vb0);
            vdot1 = vfmaq_f32(vdot1, va1, vb1);
            vnorm_a0 = vfmaq_f32(vnorm_a0, va0, va0);
            vnorm_a1 = vfmaq_f32(vnorm_a1, va1, va1);
            vnorm_b0 = vfmaq_f32(vnorm_b0, vb0, vb0);
            vnorm_b1 = vfmaq_f32(vnorm_b1, vb1, vb1);
        }

        let mut vdot = vaddq_f32(vdot0, vdot1);
        let mut vnorm_a = vaddq_f32(vnorm_a0, vnorm_a1);
        let mut vnorm_b = vaddq_f32(vnorm_b0, vnorm_b1);
        let chunks = n / 4;
        for i in (chunks2 * 2)..chunks {
            let va = vld1q_f32(a_ptr.add(i * 4));
            let vb = vld1q_f32(b_ptr.add(i * 4));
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
        if denom < 1e-10 {
            0.0
        } else {
            1.0 - (dot / denom)
        }
    }

    /// Batch L2 distances with query vector hoisting.
    ///
    /// Loads each query chunk once and reuses across row pairs, halving
    /// query memory traffic and interleaving two rows to hide load latency.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn l2_batch_f32(
        matrix: &[f32],
        query: &[f32],
        m: usize,
        dim: usize,
        out: &mut [f32],
    ) {
        let chunks = dim / 4;
        let q_ptr = query.as_ptr();
        let m_ptr = matrix.as_ptr();

        let pairs = m / 2;
        for p in 0..pairs {
            let r0 = m_ptr.add(p * 2 * dim);
            let r1 = m_ptr.add((p * 2 + 1) * dim);
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            for c in 0..chunks {
                let q = vld1q_f32(q_ptr.add(c * 4));
                let d0 = vsubq_f32(vld1q_f32(r0.add(c * 4)), q);
                let d1 = vsubq_f32(vld1q_f32(r1.add(c * 4)), q);
                s0 = vfmaq_f32(s0, d0, d0);
                s1 = vfmaq_f32(s1, d1, d1);
            }
            let mut res0 = vaddvq_f32(s0);
            let mut res1 = vaddvq_f32(s1);
            for (j, &qv) in query.iter().enumerate().take(dim).skip(chunks * 4) {
                let d0 = *m_ptr.add(p * 2 * dim + j) - qv;
                let d1 = *m_ptr.add((p * 2 + 1) * dim + j) - qv;
                res0 += d0 * d0;
                res1 += d1 * d1;
            }
            out[p * 2] = res0;
            out[p * 2 + 1] = res1;
        }
        if !m.is_multiple_of(2) {
            let i = m - 1;
            out[i] = l2_f32(&matrix[i * dim..(i + 1) * dim], query);
        }
    }

    /// Batch inner product distances with query vector hoisting.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn ip_batch_f32(
        matrix: &[f32],
        query: &[f32],
        m: usize,
        dim: usize,
        out: &mut [f32],
    ) {
        let chunks = dim / 4;
        let q_ptr = query.as_ptr();
        let m_ptr = matrix.as_ptr();

        let pairs = m / 2;
        for p in 0..pairs {
            let r0 = m_ptr.add(p * 2 * dim);
            let r1 = m_ptr.add((p * 2 + 1) * dim);
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            for c in 0..chunks {
                let q = vld1q_f32(q_ptr.add(c * 4));
                s0 = vfmaq_f32(s0, vld1q_f32(r0.add(c * 4)), q);
                s1 = vfmaq_f32(s1, vld1q_f32(r1.add(c * 4)), q);
            }
            let mut res0 = vaddvq_f32(s0);
            let mut res1 = vaddvq_f32(s1);
            for (j, &qv) in query.iter().enumerate().take(dim).skip(chunks * 4) {
                res0 += *m_ptr.add(p * 2 * dim + j) * qv;
                res1 += *m_ptr.add((p * 2 + 1) * dim + j) * qv;
            }
            out[p * 2] = res0;
            out[p * 2 + 1] = res1;
        }
        if !m.is_multiple_of(2) {
            let i = m - 1;
            out[i] = ip_f32(&matrix[i * dim..(i + 1) * dim], query);
        }
    }

    // -----------------------------------------------------------------------
    // Scatter-pointer batch: vectors at arbitrary (non-contiguous) addresses.
    //
    // Processes 4 vectors simultaneously, sharing the query vector in registers
    // across all 4 distance computations (4 independent FMA chains).
    // -----------------------------------------------------------------------

    /// NEON scatter L2 batch.
    ///
    /// # Safety
    /// Each `ptrs[i]` must point to at least `dim` readable f32s.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn l2_scatter_f32(ptrs: &[*const f32], query: &[f32], dim: usize, out: &mut [f32]) {
        let n = ptrs.len();
        let chunks = dim / 4;
        let q_ptr = query.as_ptr();
        // Prefetch distance: 16 cache lines ahead (1024 bytes = 256 floats).
        const PF_DIST: usize = 256;

        // Process groups of 4 vectors at a time.
        let quads = n / 4;
        for g in 0..quads {
            let p0 = ptrs[g * 4];
            let p1 = ptrs[g * 4 + 1];
            let p2 = ptrs[g * 4 + 2];
            let p3 = ptrs[g * 4 + 3];
            // Prefetch first cache lines of next group's vectors.
            if g + 1 < quads {
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4], options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4+1], options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4+2], options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4+3], options(nostack, preserves_flags));
            }
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            for c in 0..chunks {
                let off = c * 4;
                // Prefetch ahead every 4 chunks (every cache line boundary).
                if c & 3 == 0 {
                    let pf = off + PF_DIST;
                    if pf < dim {
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p0.add(pf), options(nostack, preserves_flags));
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p1.add(pf), options(nostack, preserves_flags));
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p2.add(pf), options(nostack, preserves_flags));
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p3.add(pf), options(nostack, preserves_flags));
                    }
                }
                let q = vld1q_f32(q_ptr.add(off));
                let d0 = vsubq_f32(vld1q_f32(p0.add(off)), q);
                let d1 = vsubq_f32(vld1q_f32(p1.add(off)), q);
                let d2 = vsubq_f32(vld1q_f32(p2.add(off)), q);
                let d3 = vsubq_f32(vld1q_f32(p3.add(off)), q);
                s0 = vfmaq_f32(s0, d0, d0);
                s1 = vfmaq_f32(s1, d1, d1);
                s2 = vfmaq_f32(s2, d2, d2);
                s3 = vfmaq_f32(s3, d3, d3);
            }
            let mut r0 = vaddvq_f32(s0);
            let mut r1 = vaddvq_f32(s1);
            let mut r2 = vaddvq_f32(s2);
            let mut r3 = vaddvq_f32(s3);
            for j in (chunks * 4)..dim {
                let qv = *q_ptr.add(j);
                let d0 = *p0.add(j) - qv;
                let d1 = *p1.add(j) - qv;
                let d2 = *p2.add(j) - qv;
                let d3 = *p3.add(j) - qv;
                r0 += d0 * d0;
                r1 += d1 * d1;
                r2 += d2 * d2;
                r3 += d3 * d3;
            }
            out[g * 4] = r0;
            out[g * 4 + 1] = r1;
            out[g * 4 + 2] = r2;
            out[g * 4 + 3] = r3;
        }
        for i in (quads * 4)..n {
            let vec = std::slice::from_raw_parts(ptrs[i], dim);
            out[i] = l2_f32(vec, query);
        }
    }

    /// NEON scatter IP batch.
    ///
    /// # Safety
    /// Each `ptrs[i]` must point to at least `dim` readable f32s.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn ip_scatter_f32(ptrs: &[*const f32], query: &[f32], dim: usize, out: &mut [f32]) {
        let n = ptrs.len();
        let chunks = dim / 4;
        let q_ptr = query.as_ptr();
        const PF_DIST: usize = 256;

        let quads = n / 4;
        for g in 0..quads {
            let p0 = ptrs[g * 4];
            let p1 = ptrs[g * 4 + 1];
            let p2 = ptrs[g * 4 + 2];
            let p3 = ptrs[g * 4 + 3];
            if g + 1 < quads {
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4], options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4+1], options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4+2], options(nostack, preserves_flags));
                std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptrs[(g+1)*4+3], options(nostack, preserves_flags));
            }
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            for c in 0..chunks {
                let off = c * 4;
                if c & 3 == 0 {
                    let pf = off + PF_DIST;
                    if pf < dim {
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p0.add(pf), options(nostack, preserves_flags));
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p1.add(pf), options(nostack, preserves_flags));
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p2.add(pf), options(nostack, preserves_flags));
                        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p3.add(pf), options(nostack, preserves_flags));
                    }
                }
                let q = vld1q_f32(q_ptr.add(off));
                s0 = vfmaq_f32(s0, vld1q_f32(p0.add(off)), q);
                s1 = vfmaq_f32(s1, vld1q_f32(p1.add(off)), q);
                s2 = vfmaq_f32(s2, vld1q_f32(p2.add(off)), q);
                s3 = vfmaq_f32(s3, vld1q_f32(p3.add(off)), q);
            }
            let mut r0 = vaddvq_f32(s0);
            let mut r1 = vaddvq_f32(s1);
            let mut r2 = vaddvq_f32(s2);
            let mut r3 = vaddvq_f32(s3);
            for j in (chunks * 4)..dim {
                let qv = *q_ptr.add(j);
                r0 += *p0.add(j) * qv;
                r1 += *p1.add(j) * qv;
                r2 += *p2.add(j) * qv;
                r3 += *p3.add(j) * qv;
            }
            out[g * 4] = r0;
            out[g * 4 + 1] = r1;
            out[g * 4 + 2] = r2;
            out[g * 4 + 3] = r3;
        }
        for i in (quads * 4)..n {
            let vec = std::slice::from_raw_parts(ptrs[i], dim);
            out[i] = ip_f32(vec, query);
        }
    }
}
