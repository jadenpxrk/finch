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
    /// Train k-means with Forgy initialization and parallel assignment
    pub fn train(
        vectors: &[Vec<f32>],
        dim: usize,
        config: &IvfIndexParams,
    ) -> ZResult<Self> {
        let n = vectors.len();
        if n == 0 {
            return Err(Status::invalid_argument("no vectors to cluster"));
        }
        let n_list = config.n_list.min(n);

        // Forgy initialization: pick n_list random vectors as initial centroids
        let mut rng = rand::thread_rng();
        let mut centroid_indices: Vec<usize> = (0..n).collect();
        // Partial Fisher-Yates shuffle
        for i in 0..n_list {
            let j = i + rng.gen_range(0..(n - i));
            centroid_indices.swap(i, j);
        }

        let mut centroids: Vec<Vec<f32>> = centroid_indices[..n_list]
            .iter()
            .map(|&i| vectors[i].clone())
            .collect();

        let metric = make_metric(config.metric);

        let mut assignments = vec![0usize; n];

        for _iter in 0..config.n_iters {
            // Assignment step (parallel)
            let flat_centroids: Vec<f32> = centroids.iter().flat_map(|c| c.iter().cloned()).collect();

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
