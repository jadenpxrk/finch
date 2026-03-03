//! Integration tests for finch vector database

use std::sync::Arc;
use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionOptions, CollectionSchema,
    CreateIndexOptions, DataType, FieldSchema, FlatIndexParams, GroupByVectorQuery,
    HnswIndexParams, IndexParams, MetricType, OptimizeOptions, QueryParams,
    VectorQuery, MAX_DOC_COUNT_PER_SEGMENT, MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD, Doc, Value,
};
use finch_db::Collection;

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("finch_test_{}", name));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn basic_schema(dim: usize) -> CollectionSchema {
    CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(dim))
        .with_field(FieldSchema::new("label", DataType::String))
}

fn make_doc(pk: &str, vec: Vec<f32>, label: &str) -> Doc {
    Doc::new(pk).set("emb", vec).set("label", label)
}

// ── Lifecycle ─────────────────────────────────────────────────────────────────

#[test]
fn test_collection_lifecycle() {
    let path = temp_dir("lifecycle");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default())
        .expect("create_and_open");

    let stats = col.stats().expect("stats");
    assert_eq!(stats.doc_count, 0);
    assert_eq!(stats.segment_count, 1);

    // Double-create should fail
    let schema2 = basic_schema(4);
    assert!(Collection::create_and_open(&path, schema2, CollectionOptions::default()).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_open_missing() {
    let path = temp_dir("missing");
    assert!(Collection::open(&path, CollectionOptions::default()).is_err());
}

// ── Insert / Query ─────────────────────────────────────────────────────────────

#[test]
fn test_insert_and_query_writing_segment() {
    let path = temp_dir("insert_query");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs = vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "alpha"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "beta"),
        make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "gamma"),
    ];
    let statuses = col.insert(docs).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()), "all inserts should succeed");

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 3);

    // Nearest to [1,0,0,0] should be d1
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_duplicate_pk() {
    let path = temp_dir("dup_pk");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")]).unwrap();
    let results = col.insert(vec![make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "b")]).unwrap();
    assert!(results[0].is_err(), "duplicate pk should fail");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Upsert / Update ───────────────────────────────────────────────────────────

#[test]
fn test_upsert() {
    let path = temp_dir("upsert");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert then upsert (should replace)
    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "original")]).unwrap();
    col.upsert(vec![make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "updated")]).unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 1); // Still 1 after upsert

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert!(fetched.contains_key("d1"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_update_existing() {
    let path = temp_dir("update");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "old")]).unwrap();
    let upd = col.update(vec![make_doc("d1", vec![0.5, 0.5, 0.0, 0.0], "new")]).unwrap();
    assert!(upd[0].is_ok());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_update_nonexistent() {
    let path = temp_dir("update_ne");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let results = col.update(vec![make_doc("ghost", vec![1.0, 0.0, 0.0, 0.0], "x")]).unwrap();
    assert!(results[0].is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Delete ────────────────────────────────────────────────────────────────────

#[test]
fn test_delete_by_pk() {
    let path = temp_dir("delete");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();

    let del = col.delete(vec!["d1".to_string()]).unwrap();
    assert!(del[0].is_ok());

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 1);

    // d1 should no longer appear in query results
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5);
    let results = col.query(q).unwrap();
    assert!(results.iter().all(|d| d.pk != "d1"), "deleted doc should not appear in results");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_delete_nonexistent() {
    let path = temp_dir("delete_ne");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let results = col.delete(vec!["ghost".to_string()]).unwrap();
    assert!(results[0].is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_delete_by_filter() {
    let path = temp_dir("delete_filter");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("score", 10.0f32),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]).set("score", 2.0f32),
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]).set("score", 8.0f32),
    ]).unwrap();

    let status = col.delete_by_filter("score < 5.0").unwrap();
    assert!(status.is_ok());

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 2); // d2 deleted

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Fetch ─────────────────────────────────────────────────────────────────────

#[test]
fn test_fetch_by_pk() {
    let path = temp_dir("fetch");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("pk1", vec![1.0, 0.0, 0.0, 0.0], "alice")]).unwrap();

    let fetched = col.fetch(vec!["pk1".to_string(), "missing".to_string()]).unwrap();
    assert!(fetched.contains_key("pk1"));
    assert!(!fetched.contains_key("missing"));
    assert_eq!(fetched["pk1"].pk, "pk1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Filter queries ────────────────────────────────────────────────────────────

#[test]
fn test_query_with_eq_filter() {
    let path = temp_dir("filter_eq");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "cat"),
        make_doc("d2", vec![0.9, 0.1, 0.0, 0.0], "dog"),
        make_doc("d3", vec![0.8, 0.2, 0.0, 0.0], "cat"),
    ]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("label = 'cat'");
    let results = col.query(q).unwrap();

    assert!(!results.is_empty());
    for doc in &results {
        assert_eq!(doc.get_string("label").unwrap().unwrap(), "cat");
    }
    // Should not include "dog"
    assert!(results.iter().all(|d| d.pk != "d2"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_gt_filter() {
    let path = temp_dir("filter_gt");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("score", 10.0f32),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("score", 5.0f32),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("score", 2.0f32),
    ]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("score > 4.0");
    let results = col.query(q).unwrap();

    assert!(results.len() <= 2);
    for doc in &results {
        let score = doc.get_f32("score").unwrap().unwrap();
        assert!(score > 4.0, "score {} should be > 4.0", score);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_and_filter() {
    let path = temp_dir("filter_and");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("score", 10.0f32).set("label", "good"),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("score", 10.0f32).set("label", "bad"),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("score", 2.0f32).set("label", "good"),
    ]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("score > 5.0 AND label = 'good'");
    let results = col.query(q).unwrap();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "a");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Flush and persisted segment search ────────────────────────────────────────

#[test]
fn test_flush_creates_persisted_segment() {
    let path = temp_dir("flush");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "alpha")]).unwrap();

    let stats_before = col.stats().unwrap();
    assert_eq!(stats_before.segment_count, 1); // Only writing segment

    col.flush().unwrap();

    let stats_after = col.stats().unwrap();
    assert_eq!(stats_after.segment_count, 2); // Writing + persisted

    // Doc should still be queryable from persisted segment
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Create Index ──────────────────────────────────────────────────────────────

#[test]
fn test_create_flat_index_and_search() {
    let path = temp_dir("flat_index");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
        make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "c"),
    ]).unwrap();

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();

    // After create_index, the writing segment is flushed and index is built
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── DDL: add / drop / alter column ───────────────────────────────────────────

#[test]
fn test_add_column() {
    let path = temp_dir("add_col");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.add_column(
        FieldSchema::new("tags", DataType::String),
        AddColumnOptions::default(),
    ).unwrap();

    let info = col.schema_info();
    assert!(info.has_field("tags"), "tags field should exist after add_column");

    // Adding the same field again should fail
    let err = col.add_column(
        FieldSchema::new("tags", DataType::String),
        AddColumnOptions::default(),
    );
    assert!(err.is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_column() {
    let path = temp_dir("drop_col");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.drop_column("label").unwrap();
    let info = col.schema_info();
    assert!(!info.has_field("label"), "label field should be gone after drop_column");

    // Dropping non-existent field should fail
    assert!(col.drop_column("nonexistent").is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_alter_column_rename() {
    let path = temp_dir("alter_col");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.alter_column("label", Some("category"), AlterColumnOptions::default()).unwrap();
    let info = col.schema_info();
    assert!(!info.has_field("label"), "old name should be gone");
    assert!(info.has_field("category"), "new name should exist");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Optimize (segment merging) ────────────────────────────────────────────────

#[test]
fn test_optimize_merges_segments() {
    let path = temp_dir("optimize");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(2); // Very small to force multiple segments

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert enough docs to create multiple segments
    for i in 0..6 {
        let pk = format!("d{}", i);
        let vec = vec![i as f32, 0.0, 0.0, 0.0];
        col.insert(vec![Doc::new(&pk).set("emb", vec)]).unwrap();
    }

    // Flush to push to persisted segments
    col.flush().unwrap();
    let stats_before = col.stats().unwrap();
    let segs_before = stats_before.segment_count;

    col.optimize(OptimizeOptions::default()).unwrap();

    let stats_after = col.stats().unwrap();
    // After merging, there should be fewer segments
    assert!(
        stats_after.segment_count <= segs_before,
        "optimize should not increase segment count"
    );
    // All docs should still be queryable
    assert_eq!(stats_after.doc_count, 6);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── GroupBy query ─────────────────────────────────────────────────────────────

#[test]
fn test_group_by_query() {
    let path = temp_dir("group_by");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("category", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("category", "A"),
        Doc::new("d2").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("category", "A"),
        Doc::new("d3").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]).set("category", "B"),
        Doc::new("d4").set("emb", vec![0.0f32, 0.9, 0.1, 0.0]).set("category", "B"),
    ]).unwrap();

    let base = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10);
    let group_query = GroupByVectorQuery {
        base,
        group_by_field: "category".to_string(),
        // reference parity: group_topk = groups, group_count = docs per group
        group_count: 1,
        group_topk: 2,
    };

    let results = col.group_by_query(group_query).unwrap();
    // Should have at most 2 groups
    assert!(results.len() <= 2);
    // Each group should have at most 1 doc
    for group in &results {
        assert!(group.docs.len() <= 1);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Persistence / reopen ──────────────────────────────────────────────────────

#[test]
fn test_reopen_collection() {
    let path = temp_dir("reopen");
    let schema = basic_schema(4);

    // Create and populate
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "alpha")]).unwrap();
        col.flush().unwrap();
        // col dropped here, lock released
    }

    // Reopen and verify
    {
        let col = Collection::open(&path, CollectionOptions::default()).unwrap();
        let stats = col.stats().unwrap();
        assert_eq!(stats.doc_count, 1);

        let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
        assert!(fetched.contains_key("d1"));

        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
        let results = col.query(q).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].pk, "d1");
    }

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_reopen_preserves_schema() {
    let path = temp_dir("reopen_schema");
    let schema = CollectionSchema::new("my_col")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(8))
        .with_field(FieldSchema::new("title", DataType::String))
        .with_field(FieldSchema::new("score", DataType::Float32));

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        drop(col);
    }

    {
        let col = Collection::open(&path, CollectionOptions::default()).unwrap();
        let info = col.schema_info();
        assert_eq!(info.name, "my_col");
        assert!(info.has_field("emb"));
        assert!(info.has_field("title"));
        assert!(info.has_field("score"));
    }

    std::fs::remove_dir_all(&path).ok();
}

// ── Schema validation ─────────────────────────────────────────────────────────

#[test]
fn test_schema_validation_empty_name() {
    let path = temp_dir("schema_val");
    let schema = CollectionSchema::new("")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));
    assert!(Collection::create_and_open(&path, schema, CollectionOptions::default()).is_err());
}

#[test]
fn test_schema_validation_vector_no_dim() {
    let path = temp_dir("schema_dim");
    // Vector field without dimension should fail validation
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32)); // no dimension
    assert!(Collection::create_and_open(&path, schema, CollectionOptions::default()).is_err());
}

#[test]
fn test_schema_default_max_docs_matches_compat_default() {
    let schema = CollectionSchema::new("test");
    assert_eq!(schema.max_doc_count_per_segment, MAX_DOC_COUNT_PER_SEGMENT);
}

#[test]
fn test_schema_validation_rejects_too_small_segment_limit() {
    let path = temp_dir("schema_small_seg");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD - 1);
    assert!(Collection::create_and_open(&path, schema, CollectionOptions::default()).is_err());
}

// ── HNSW index ───────────────────────────────────────────────────────────────

#[test]
fn test_hnsw_index_search() {
    let path = temp_dir("hnsw");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(8));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert 20 docs to give HNSW something to work with
    let docs: Vec<Doc> = (0..20).map(|i| {
        let mut v = vec![0.0f32; 8];
        v[i % 8] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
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
    ).unwrap();

    let q = VectorQuery::new("emb", {
        let mut v = vec![0.0f32; 8];
        v[0] = 1.0;
        v
    }, 3).with_params(QueryParams { ef: Some(50), n_probe: None });

    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    // Top result should be d0 (exact match with first basis vector)
    assert_eq!(results[0].pk, "d0");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Concurrent reads ──────────────────────────────────────────────────────────

#[test]
fn test_concurrent_reads() {
    let path = temp_dir("concurrent");
    let schema = basic_schema(4);
    let col = Arc::new(
        Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap()
    );

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();

    // Spawn 4 concurrent query threads
    let handles: Vec<_> = (0..4).map(|_| {
        let col_clone = col.clone();
        std::thread::spawn(move || {
            let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
            let results = col_clone.query(q).unwrap();
            assert!(!results.is_empty());
        })
    }).collect();

    for h in handles {
        h.join().unwrap();
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Schema info ───────────────────────────────────────────────────────────────

#[test]
fn test_stats_with_deletes() {
    let path = temp_dir("stats_del");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
        make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "c"),
    ]).unwrap();

    assert_eq!(col.stats().unwrap().doc_count, 3);

    col.delete(vec!["d1".to_string(), "d3".to_string()]).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
