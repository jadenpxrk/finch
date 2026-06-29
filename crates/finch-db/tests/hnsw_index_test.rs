mod common;
use common::*;

// ── HNSW index ───────────────────────────────────────────────────────────────

#[test]
fn test_hnsw_index_search() {
    let path = temp_dir("hnsw");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(8));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert 20 docs to give HNSW something to work with
    let docs: Vec<Doc> = (0..20)
        .map(|i| {
            let mut v = vec![0.0f32; 8];
            v[i % 8] = 1.0;
            Doc::new(format!("d{}", i)).set("emb", v)
        })
        .collect();
    col.insert(docs).unwrap();

    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams {
            m: 8,
            ef_construction: 100,
            scaling_factor: 50,
            metric: MetricType::L2,
            quantize: Default::default(),
            build_concurrency: None,
        }),
        CreateIndexOptions::default(),
    )
    .unwrap();

    let q = VectorQuery::new(
        "emb",
        {
            let mut v = vec![0.0f32; 8];
            v[0] = 1.0;
            v
        },
        3,
    )
    .with_params(QueryParams {
        ef: Some(50),
        n_probe: None,
        ..Default::default()
    });

    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    // Top result should be any of d0, d8, d16 — all have vector [1,0,0,0,0,0,0,0]
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(
        top_idx % 8,
        0,
        "Expected a doc from the [1,0,...] cluster as top result, got {}",
        results[0].pk
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
