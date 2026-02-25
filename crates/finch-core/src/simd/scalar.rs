//! Pure scalar (no SIMD) fallback implementations

/// Scalar L2 squared distance
pub fn l2_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Scalar inner product
pub fn ip_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Scalar cosine distance (1 - cosine_similarity)
pub fn cosine_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom < 1e-10 {
        // zvec parity: if either vector has zero magnitude, treat cosine distance as 0.0
        // rather than max distance.
        0.0
    } else {
        1.0 - (dot / denom)
    }
}

/// Scalar Hamming distance (popcount of XOR)
pub fn hamming_u8_scalar(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Scalar batch L2 (row-major matrix)
pub fn l2_batch_f32_scalar(matrix: &[f32], query: &[f32], m: usize, dim: usize, out: &mut [f32]) {
    for i in 0..m {
        let row = &matrix[i * dim..(i + 1) * dim];
        out[i] = l2_f32_scalar(row, query);
    }
}

/// Scalar batch inner product (row-major matrix)
pub fn ip_batch_f32_scalar(matrix: &[f32], query: &[f32], m: usize, dim: usize, out: &mut [f32]) {
    for i in 0..m {
        let row = &matrix[i * dim..(i + 1) * dim];
        out[i] = ip_f32_scalar(row, query);
    }
}
