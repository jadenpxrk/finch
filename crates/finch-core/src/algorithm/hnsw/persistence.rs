use super::*;

impl HnswBuilder {
    pub fn dump(&self, storage: &mut dyn StorageWriter) -> ZResult<()> {
        let keys = &self.keys;
        let vectors = &self.vectors;
        let levels = &self.levels;
        let l0 = &self.l0_neighbors;
        let upper = &self.upper_neighbors;

        let n = keys.len();

        // Write keys
        let mut keys_buf = Vec::with_capacity(n * 8);
        for &k in keys.iter() {
            keys_buf.write_u64::<LittleEndian>(k).unwrap();
        }
        storage.write_segment(SEG_KEYS, &keys_buf)?;

        // Write vectors (either raw f32 or quantized bytes)
        let raw_vec_bytes = bytes_per_vector(self.params.quantize, self.dim);
        let vec_stride_bytes = aligned_vector_stride_bytes(raw_vec_bytes);
        let mut vec_buf: Vec<u8> = Vec::with_capacity(n * vec_stride_bytes);
        for i in 0..n {
            let start = i * self.vec_stride_floats;
            let v = &vectors[start..start + self.dim];
            quantize_append(self.params.quantize, v, &mut vec_buf);
            if vec_stride_bytes > raw_vec_bytes {
                vec_buf.resize(vec_buf.len() + (vec_stride_bytes - raw_vec_bytes), 0u8);
            }
        }
        storage.write_segment(SEG_VECTORS, &vec_buf)?;

        // Write levels
        let mut lev_buf = Vec::with_capacity(n * 4);
        for &lv in levels.iter() {
            lev_buf.write_u32::<LittleEndian>(lv).unwrap();
        }
        storage.write_segment(SEG_LEVELS, &lev_buf)?;

        // Write L0 neighbors (n × 2m u32 entries)
        let l0_m = self.params.m * 2;
        let mut l0_buf = Vec::with_capacity(n * l0_m * 4);
        for &nb in l0.iter().take(n * l0_m) {
            l0_buf.write_u32::<LittleEndian>(nb).unwrap();
        }
        storage.write_segment(SEG_L0_NEIGHBORS, &l0_buf)?;

        // Write upper neighbors (variable length per level)
        let max_level = self.max_level;
        let mut upper_buf: Vec<u8> = Vec::new();
        let mut upper_idx_buf: Vec<u8> = Vec::new();
        upper_buf
            .write_u32::<LittleEndian>(max_level as u32)
            .unwrap();
        upper_idx_buf
            .write_u32::<LittleEndian>(max_level as u32)
            .unwrap();
        for level in upper {
            upper_buf
                .write_u32::<LittleEndian>(level.offsets.len() as u32)
                .unwrap();
            upper_idx_buf
                .write_u32::<LittleEndian>(level.offsets.len() as u32)
                .unwrap();
            upper_idx_buf
                .write_u32::<LittleEndian>(self.params.m as u32)
                .unwrap();
            for &off in &level.offsets {
                if off == u32::MAX {
                    upper_buf.write_u32::<LittleEndian>(0).unwrap();
                    upper_idx_buf.write_u32::<LittleEndian>(u32::MAX).unwrap();
                    continue;
                }
                upper_buf
                    .write_u32::<LittleEndian>(self.params.m as u32)
                    .unwrap();
                upper_idx_buf
                    .write_u32::<LittleEndian>(upper_buf.len() as u32)
                    .unwrap();
                let off = off as usize;
                for &nb in level.neighbors[off..off + self.params.m].iter() {
                    upper_buf.write_u32::<LittleEndian>(nb).unwrap();
                }
            }
        }
        storage.write_segment(SEG_UPPER_NEIGHBORS, &upper_buf)?;
        storage.write_segment(SEG_UPPER_INDEX, &upper_idx_buf)?;

        // Write meta
        let ep = self.entry_point;
        let mut meta_buf = Vec::new();
        meta_buf.write_u64::<LittleEndian>(n as u64).unwrap();
        meta_buf.write_u64::<LittleEndian>(self.dim as u64).unwrap();
        meta_buf.write_u32::<LittleEndian>(ep).unwrap();
        meta_buf
            .write_u32::<LittleEndian>(max_level as u32)
            .unwrap();
        meta_buf
            .write_u32::<LittleEndian>(self.params.m as u32)
            .unwrap();
        meta_buf
            .write_u32::<LittleEndian>(self.params.ef_construction as u32)
            .unwrap();
        meta_buf
            .write_u32::<LittleEndian>(self.params.quantize as u32)
            .unwrap();
        meta_buf
            .write_u32::<LittleEndian>(vec_stride_bytes as u32)
            .unwrap();
        meta_buf
            .write_u32::<LittleEndian>(if self.normalize_cosine { 1 } else { 0 })
            .unwrap();
        storage.write_segment(SEG_META, &meta_buf)?;

        Ok(())
    }
}
