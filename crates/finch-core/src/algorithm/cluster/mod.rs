//! K-means clustering for IVF index training

use rand::Rng;
use rayon::prelude::*;
use finch_types::{IvfIndexParams, Status, ZResult};
use crate::metric::{make_metric, Metric};

/// K-means clustering result
pub struct KmeansCluster {
    pub centroids: Vec<Vec<f32>>,  // n_list × dim
    pub dim: usize,
    pub n_list: usize,
}

impl KmeansCluster {
    /// Train k-means with k-means++ initialization and parallel assignment
    pub fn train(
        vectors: &[Vec<f32>],
        dim: usize,
        config: &IvfIndexParams,
    ) -> ZResult<Self> {
        let n = vectors.len();
        if n == 0 {
            return Err(Status::invalid_argument("no vectors to cluster"));
        }
        // VectorDBBench (and reference-style configs) treat `n_list=0` as "auto".
        //
        // Use a Faiss-like heuristic: n_list ≈ sqrt(N), clamped to [1, 1024] and [1, N].
        // This avoids creating too many tiny cells for small datasets (which would
        // require probing many cells to get reasonable recall).
        let requested = if config.n_list == 0 {
            let auto = (n as f64).sqrt().round() as usize;
            auto.clamp(1, 1024)
        } else {
            config.n_list
        };
        let n_list = requested.min(n).max(1);

        // k-means++ initialization: pick a diverse set of initial centroids.
        let mut rng = rand::thread_rng();
        let metric = make_metric(config.metric);
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(n_list);

        // Choose the first centroid uniformly at random.
        let first = rng.gen_range(0..n);
        centroids.push(vectors[first].clone());

        // Track each point's distance to its nearest chosen centroid.
        let mut best_dists: Vec<f32> = vectors
            .iter()
            .map(|v| metric.distance(v, &centroids[0]))
            .collect();

        while centroids.len() < n_list {
            let mut total: f64 = 0.0;
            for &d in &best_dists {
                // Distances are non-negative for supported metrics; guard against NaN/Inf.
                if d.is_finite() && d > 0.0 {
                    total += d as f64;
                }
            }

            let next_idx = if total <= 0.0 || !total.is_finite() {
                rng.gen_range(0..n)
            } else {
                let mut r = rng.gen::<f64>() * total;
                let mut chosen = 0usize;
                for (i, &d) in best_dists.iter().enumerate() {
                    if !d.is_finite() || d <= 0.0 {
                        continue;
                    }
                    r -= d as f64;
                    if r <= 0.0 {
                        chosen = i;
                        break;
                    }
                }
                chosen
            };

            let new_c = vectors[next_idx].clone();
            centroids.push(new_c);
            let last = centroids.len() - 1;
            for (i, v) in vectors.iter().enumerate() {
                let d = metric.distance(v, &centroids[last]);
                if d.is_finite() && d < best_dists[i] {
                    best_dists[i] = d;
                }
            }
        }

        let mut assignments = vec![0usize; n];

        for _iter in 0..config.n_iters {
            // Assignment step (parallel)
            assignments.par_iter_mut().enumerate().for_each(|(i, asgn)| {
                let v = &vectors[i];
                let mut best = (0, f32::INFINITY);
                for (c_idx, c) in centroids.iter().enumerate() {
                    let d = metric.distance(v, c);
                    if d < best.1 {
                        best = (c_idx, d);
                    }
                }
                *asgn = best.0;
            });

            // Update step: recompute centroids as mean of assigned vectors
            let mut sums = vec![vec![0.0f64; dim]; n_list];
            let mut counts = vec![0usize; n_list];

            for (i, &asgn) in assignments.iter().enumerate() {
                counts[asgn] += 1;
                for (d, &x) in sums[asgn].iter_mut().zip(vectors[i].iter()) {
                    *d += x as f64;
                }
            }

            // Handle empty clusters: reinitialize to random vector
            for c_idx in 0..n_list {
                if counts[c_idx] == 0 {
                    let rand_idx = rng.gen_range(0..n);
                    centroids[c_idx] = vectors[rand_idx].clone();
                } else {
                    let cnt = counts[c_idx] as f64;
                    centroids[c_idx] = sums[c_idx].iter().map(|&s| (s / cnt) as f32).collect();
                }
            }
        }

        Ok(KmeansCluster { centroids, dim, n_list })
    }

    /// Find nearest centroid to a query vector
    pub fn find_nearest(&self, query: &[f32], metric: &dyn Metric) -> usize {
        let mut best = (0, f32::INFINITY);
        for (i, c) in self.centroids.iter().enumerate() {
            let d = metric.distance(query, c);
            if d < best.1 {
                best = (i, d);
            }
        }
        best.0
    }

    /// Find n_probe nearest centroids to a query vector
    pub fn find_nearest_n(&self, query: &[f32], n_probe: usize, metric: &dyn Metric) -> Vec<usize> {
        let mut dists: Vec<(usize, f32)> = self.centroids.iter().enumerate()
            .map(|(i, c)| (i, metric.distance(query, c)))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        dists.iter().take(n_probe).map(|&(i, _)| i).collect()
    }
}
