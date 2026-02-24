//! Integration tests for finch vector database

use std::sync::Arc;
use finch_types::{
    AddColumnOptions, AlterColumnOptions, CollectionOptions, CollectionSchema,
    CreateIndexOptions, DataType, FieldSchema, FlatIndexParams, GroupByVectorQuery,
    HnswIndexParams, InvertIndexParams, IvfIndexParams, IndexParams, MetricType,
    OptimizeOptions, QuantizeType, QueryParams, StatusCode, VectorQuery, MAX_DOC_COUNT_PER_SEGMENT,
    MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD, Doc, Value,
};
use finch_db::Collection;
use half::f16;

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
fn test_destroy_removes_collection_dir() {
    let path = temp_dir("destroy");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default())
        .expect("create_and_open");
    assert!(path.exists());

    let col = match Arc::try_unwrap(col) {
        Ok(col) => col,
        Err(_) => panic!("collection should have a single Arc owner in this test"),
    };
    col.destroy().expect("destroy should succeed");
    assert!(!path.exists());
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
fn test_insert_vector_fp16_and_int8_are_accepted_and_searchable() {
    let path = temp_dir("insert_vec_fp16_int8");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb16", DataType::VectorFp16).with_dimension(4))
        .with_field(FieldSchema::new("emb8", DataType::VectorInt8).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb16", vec![f16::from_f32(1.0), f16::from_f32(0.0), f16::from_f32(0.0), f16::from_f32(0.0)])
            .set("emb8", vec![1i8, 0, 0, 0]),
        Doc::new("b")
            .set("emb16", vec![f16::from_f32(0.0), f16::from_f32(1.0), f16::from_f32(0.0), f16::from_f32(0.0)])
            .set("emb8", vec![0i8, 1, 0, 0]),
    ]).unwrap();

    // Query against both fields (writing segment).
    let q16 = VectorQuery::new("emb16", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r16 = col.query(q16).unwrap();
    assert_eq!(r16[0].pk, "a");

    let q8 = VectorQuery::new("emb8", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r8 = col.query(q8).unwrap();
    assert_eq!(r8[0].pk, "a");

    // Persist and query again.
    col.flush().unwrap();
    let q16 = VectorQuery::new("emb16", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r16 = col.query(q16).unwrap();
    assert_eq!(r16[0].pk, "a");

    let q8 = VectorQuery::new("emb8", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r8 = col.query(q8).unwrap();
    assert_eq!(r8[0].pk, "a");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_vector_fp64_int16_int4_are_accepted_and_searchable() {
    let path = temp_dir("insert_vec_fp64_int16_int4");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb64", DataType::VectorFp64).with_dimension(4))
        .with_field(FieldSchema::new("emb16", DataType::VectorInt16).with_dimension(4))
        .with_field(FieldSchema::new("emb4", DataType::VectorInt4).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb64", vec![1.0f64, 0.0, 0.0, 0.0])
            .set("emb16", vec![1i16, 0, 0, 0])
            .set("emb4", vec![1i8, 0, 0, 0]),
        Doc::new("b")
            .set("emb64", vec![0.0f64, 1.0, 0.0, 0.0])
            .set("emb16", vec![0i16, 1, 0, 0])
            .set("emb4", vec![0i8, 1, 0, 0]),
    ])
    .unwrap();

    let q64 = VectorQuery::new("emb64", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r64 = col.query(q64).unwrap();
    assert_eq!(r64[0].pk, "a");

    let q16 = VectorQuery::new("emb16", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r16 = col.query(q16).unwrap();
    assert_eq!(r16[0].pk, "a");

    let q4 = VectorQuery::new("emb4", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r4 = col.query(q4).unwrap();
    assert_eq!(r4[0].pk, "a");

    col.flush().unwrap();

    let q64 = VectorQuery::new("emb64", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r64 = col.query(q64).unwrap();
    assert_eq!(r64[0].pk, "a");

    let q16 = VectorQuery::new("emb16", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r16 = col.query(q16).unwrap();
    assert_eq!(r16[0].pk, "a");

    let q4 = VectorQuery::new("emb4", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    let r4 = col.query(q4).unwrap();
    assert_eq!(r4[0].pk, "a");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_vector_binary32_and_binary64_are_accepted_and_searchable() {
    let path = temp_dir("insert_vec_binary");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("b32", DataType::VectorBinary32).with_dimension(2))
        .with_field(FieldSchema::new("b64", DataType::VectorBinary64).with_dimension(1));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("b32", vec![0u32, 0])
            .set("b64", vec![0u64]),
        Doc::new("b")
            .set("b32", vec![1u32, 0])
            .set("b64", vec![1u64]),
    ])
    .unwrap();

    let q32 = VectorQuery::new_binary32("b32", vec![0u32, 0], 2);
    let r32 = col.query(q32).unwrap();
    assert_eq!(r32[0].pk, "a");

    let q64 = VectorQuery::new_binary64("b64", vec![0u64], 2);
    let r64 = col.query(q64).unwrap();
    assert_eq!(r64[0].pk, "a");

    col.flush().unwrap();

    let q32 = VectorQuery::new_binary32("b32", vec![0u32, 0], 2);
    let r32 = col.query(q32).unwrap();
    assert_eq!(r32[0].pk, "a");

    let q64 = VectorQuery::new_binary64("b64", vec![0u64], 2);
    let r64 = col.query(q64).unwrap();
    assert_eq!(r64[0].pk, "a");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_invert_prefilter_normalizes_numeric_literals() {
    let path = temp_dir("invert_numeric_norm");

    // Add a numeric scalar field with an inverted index, plus a vector index so
    // persisted-segment search takes the index+prefilter path.
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        )
        .with_field(
            FieldSchema::new("age", DataType::Int32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            Doc::new("d1")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("age", 10i32),
            Doc::new("d2")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("age", 30i32),
            Doc::new("d3")
                .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("age", 50i32),
        ])
        .unwrap();
    for s in &statuses {
        assert!(s.is_ok(), "insert status should be ok, got: {}", s);
    }

    col.flush().unwrap();

    // SQL parser produces integer literals as I64; prefilter must normalize to
    // the schema's Int32 so invert-index equality lookup works.
    let q = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 10)
        .with_filter("age = 30");
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d2");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_doc_validation_rejects_bad_pk_and_missing_required_fields() {
    let path = temp_dir("doc_validate");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String).not_null());
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Bad PK (illegal char '/')
    let statuses = col.insert(vec![
        Doc::new("bad/pk").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("label", "x"),
    ]).unwrap();
    assert!(statuses[0].is_err());

    // Missing required (not-null) field
    let statuses = col.insert(vec![
        Doc::new("ok").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
    ]).unwrap();
    assert!(statuses[0].is_err());

    // Unknown field
    let statuses = col.insert(vec![
        Doc::new("ok2")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("label", "x")
            .set("unknown", 1i64),
    ]).unwrap();
    assert!(statuses[0].is_err());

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

#[test]
fn test_write_batch_size_limit_is_enforced() {
    let path = temp_dir("write_batch_limit");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..1025)
        .map(|i| {
            Doc::new(format!("d{}", i))
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("label", "x")
        })
        .collect();
    assert!(col.insert(docs).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_output_semantics_match_compat_suite() {
    let path = temp_dir("query_output_semantics");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String))
        .with_field(FieldSchema::new("category", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("label", "alpha")
            .set("category", "science"),
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("label", "beta")
            .set("category", "math"),
    ]).unwrap();

    // Default behavior: all scalar fields returned, vectors/doc_id excluded.
    let q_default = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1);
    let default_results = col.query(q_default).unwrap();
    assert_eq!(default_results.len(), 1);
    let default_doc = &default_results[0];
    assert_eq!(default_doc.doc_id, 0);
    assert!(default_doc.fields.contains_key("label"));
    assert!(default_doc.fields.contains_key("category"));
    assert!(!default_doc.fields.contains_key("emb"));

    // Explicit include flags should expose vector and internal doc_id.
    let mut q_with_includes = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1);
    q_with_includes.include_vector = true;
    q_with_includes.include_doc_id = true;
    let include_results = col.query(q_with_includes).unwrap();
    assert_eq!(include_results.len(), 1);
    let include_doc = &include_results[0];
    assert_eq!(include_doc.pk, "d2");
    assert!(include_doc.doc_id > 0);
    assert!(include_doc.fields.contains_key("emb"));

    // Compatibility tri-state semantics:
    // Some([]) => return no fields.
    let q_no_fields = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec![]);
    let no_field_results = col.query(q_no_fields).unwrap();
    assert_eq!(no_field_results.len(), 1);
    assert!(no_field_results[0].fields.is_empty());

    // Some([...]) => return selected fields only.
    let q_selected = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string()]);
    let selected_results = col.query(q_selected).unwrap();
    assert_eq!(selected_results.len(), 1);
    let selected_doc = &selected_results[0];
    assert_eq!(selected_doc.fields.len(), 1);
    assert!(selected_doc.fields.contains_key("label"));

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
fn test_update_merges_patch_and_tombstones_old_version() {
    let path = temp_dir("update_merge_tombstone");

    // Force persisted-segment indexed search for the old version.
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2))),
        )
        .with_field(
            FieldSchema::new("label", DataType::String)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "old")]).unwrap();
    col.flush().unwrap(); // old version now persisted + indexed

    // Patch update should merge, keeping emb, and should tombstone the old doc_id.
    let statuses = col
        .update(vec![Doc::new("d1").set("label", "new")])
        .unwrap();
    assert!(statuses[0].is_ok());

    // Query for the new label must return the updated doc (writing segment brute-force).
    let mut q_new = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5).with_filter("label = 'new'");
    q_new.include_vector = true;
    let got_new = col.query(q_new).unwrap();
    assert_eq!(got_new.len(), 1);
    assert_eq!(got_new[0].pk, "d1");
    assert_eq!(got_new[0].get_str("label"), Some("new"));
    assert!(got_new[0].get_vec_f32("emb").is_some(), "update must keep original vector via merge");

    // Query for the old label must not return the tombstoned persisted version.
    let q_old = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5).with_filter("label = 'old'");
    let got_old = col.query(q_old).unwrap();
    assert!(got_old.is_empty(), "tombstoned old version must not appear");

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, 1);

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

    let statuses = col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()), "all inserts should succeed");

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
        assert_eq!(doc.get_str("label").unwrap(), "cat");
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

#[test]
fn test_query_with_in_and_not_in_filter() {
    let path = temp_dir("filter_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("rank", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("rank", 1i32),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("rank", 2i32),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("rank", 3i32),
        Doc::new("d").set("emb", vec![0.7f32, 0.3, 0.0, 0.0]).set("rank", 4i32),
    ]).unwrap();

    let q_in = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("rank IN (1, 3)");
    let in_results = col.query(q_in).unwrap();
    assert_eq!(in_results.len(), 2);
    for doc in &in_results {
        let rank = doc.get_f32("rank").unwrap().unwrap() as i32;
        assert!(rank == 1 || rank == 3, "rank {} must match IN list", rank);
    }

    let q_not_in = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("rank NOT IN (1, 3)");
    let not_in_results = col.query(q_not_in).unwrap();
    assert_eq!(not_in_results.len(), 2);
    for doc in &not_in_results {
        let rank = doc.get_f32("rank").unwrap().unwrap() as i32;
        assert!(rank == 2 || rank == 4, "rank {} must be excluded from IN list", rank);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_unknown_field_errors() {
    let path = temp_dir("filter_unknown_field");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "x")]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("nonexistent_field = 5");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("unknown field"),
        "expected unknown-field error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_type_mismatch_errors() {
    let path = temp_dir("filter_type_mismatch");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("score", 10.0f32)]).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("score = 'high'");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_contain_any_and_contain_all_filters() {
    let path = temp_dir("filter_contain");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["red".into(), "small".into()])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["blue".into(), "small".into()])),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["green".into()])),
    ]).unwrap();

    fn assert_contain_filters(col: &Collection) {
        let q_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags contain_any ('red', 'blue')");
        let any_results = col.query(q_any).unwrap();
        let any_pks: std::collections::HashSet<_> =
            any_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(any_pks.len(), 2);
        assert!(any_pks.contains("a"));
        assert!(any_pks.contains("b"));

        let q_all = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags contain_all ('blue', 'small')");
        let all_results = col.query(q_all).unwrap();
        assert_eq!(all_results.len(), 1);
        assert_eq!(all_results[0].pk, "b");

        let q_not_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags not contain_any ('red')");
        let not_any_results = col.query(q_not_any).unwrap();
        let not_any_pks: std::collections::HashSet<_> =
            not_any_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(not_any_pks.len(), 2);
        assert!(not_any_pks.contains("b"));
        assert!(not_any_pks.contains("c"));
    }

    // Validate behavior in both writing segment and persisted segments.
    assert_contain_filters(&col);
    col.flush().unwrap();
    assert_contain_filters(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_array_invert_index_supports_contain_and_array_length_filters() {
    let path = temp_dir("filter_array_invert");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("tags", DataType::ArrayString).with_index(IndexParams::Invert(
                InvertIndexParams::default(),
            )),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["red".into(), "small".into()])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["blue".into(), "small".into()])),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["green".into()])),
    ])
    .unwrap();

    fn assert_filters(col: &Collection) {
        let q_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("tags contain_any ('red', 'blue')");
        let any_results = col.query(q_any).unwrap();
        let any_pks: std::collections::HashSet<_> =
            any_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(any_pks.len(), 2);
        assert!(any_pks.contains("a"));
        assert!(any_pks.contains("b"));

        let q_len = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("array_length(tags) = 2");
        let len_results = col.query(q_len).unwrap();
        let len_pks: std::collections::HashSet<_> =
            len_results.iter().map(|d| d.pk.as_str()).collect();
        assert_eq!(len_pks.len(), 2);
        assert!(len_pks.contains("a"));
        assert!(len_pks.contains("b"));

        let q_len_gt = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("array_length(tags) > 1");
        let gt_results = col.query(q_len_gt).unwrap();
        assert_eq!(gt_results.len(), 2);
    }

    assert_filters(&col);
    col.flush().unwrap();
    assert_filters(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_contain_filters_on_uint_array_accepts_i64_input_and_persists() {
    let path = temp_dir("filter_contain_uint_array");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("nums", DataType::ArrayUint32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            // Python/JS bindings naturally encode integer lists as i64; accept and persist as u32.
            .set("nums", Value::ArrayI64(vec![1, 2])),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("nums", Value::ArrayI64(vec![3, 4])),
    ])
    .unwrap();

    fn assert_uint_array_filters(col: &Collection) {
        let q_any = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("nums contain_any (2)");
        let any_results = col.query(q_any).unwrap();
        assert_eq!(any_results.len(), 1);
        assert_eq!(any_results[0].pk, "a");

        let q_all = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_filter("nums contain_all (3, 4)");
        let all_results = col.query(q_all).unwrap();
        assert_eq!(all_results.len(), 1);
        assert_eq!(all_results[0].pk, "b");
    }

    assert_uint_array_filters(&col);
    col.flush().unwrap();
    assert_uint_array_filters(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_contain_filter_list_size_bound_and_array_op_restrictions() {
    let path = temp_dir("filter_contain_bounds");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["red".into(), "small".into()])),
    ]).unwrap();

    // zvec parity: contain list length must be <= 32.
    let mut many = Vec::new();
    for i in 0..33 {
        many.push(format!("'t{}'", i));
    }
    let filter = format!("tags contain_any ({})", many.join(", "));
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(&filter);
    assert!(col.query(q).is_err());

    // zvec parity: array fields only support contain_* ops.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("tags = 'red'");
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_with_like_wildcards() {
    let path = temp_dir("filter_like");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("name", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("name", "alice"),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("name", "alix"),
        Doc::new("c").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("name", "ali1"),
        Doc::new("d").set("emb", vec![0.7f32, 0.3, 0.0, 0.0]).set("name", "bob"),
    ]).unwrap();

    let q_prefix = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("name LIKE 'ali%'");
    let prefix_results = col.query(q_prefix).unwrap();
    assert_eq!(prefix_results.len(), 3);

    let q_suffix = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("name LIKE '%ix'");
    let suffix_results = col.query(q_suffix).unwrap();
    assert_eq!(suffix_results.len(), 1);
    assert_eq!(suffix_results[0].pk, "b");

    let q_single_char = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("name LIKE 'ali_'");
    let single_char_results = col.query(q_single_char).unwrap();
    let single_char_pks: std::collections::HashSet<_> =
        single_char_results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(single_char_pks.len(), 2);
    assert!(single_char_pks.contains("b"));
    assert!(single_char_pks.contains("c"));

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

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ]).unwrap();

    // zvec parity: add_column supports basic numeric scalar types (nullable by default).
    col.add_column(FieldSchema::new("num", DataType::Int32), AddColumnOptions::default())
        .unwrap();

    let info = col.schema_info();
    assert!(info.has_field("num"), "num field should exist after add_column");

    // Backfilled column is NULL for existing docs.
    let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
    assert!(fetched["d1"].is_null("num"));
    assert!(fetched["d2"].is_null("num"));

    // Adding the same field again should fail
    let err = col.add_column(FieldSchema::new("num", DataType::Int32), AddColumnOptions::default());
    assert!(err.is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_add_column_with_expression_backfills_values_and_persists() {
    let path = temp_dir("add_col_expr");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("a", DataType::Int32))
        .with_field(FieldSchema::new("b", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("a", 2i32)
            .set("b", 3i32),
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("a", 10i32)
            .set("b", -4i32),
    ]).unwrap();
    assert!(
        statuses.iter().all(|s| s.is_ok()),
        "all inserts should succeed (got: {:?})",
        statuses
    );

    col.add_column_with_expression(
        FieldSchema::new("c", DataType::Int32),
        Some("a + b * 2"),
        AddColumnOptions::default(),
    ).unwrap();

    let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
    assert_eq!(fetched["d1"].get("c"), Some(&Value::I32(8)));
    assert_eq!(fetched["d2"].get("c"), Some(&Value::I32(2)));

    drop(col);
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
    assert_eq!(fetched["d1"].get("c"), Some(&Value::I32(8)));
    assert_eq!(fetched["d2"].get("c"), Some(&Value::I32(2)));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_add_column_not_null_requires_expression() {
    let path = temp_dir("add_col_not_null_requires_expr");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let result = col.add_column_with_expression(
        FieldSchema::new("x", DataType::Int32).not_null(),
        None,
        AddColumnOptions::default(),
    );
    assert!(result.is_err(), "non-null add_column must provide expression");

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
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 50) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Insert enough docs to create multiple segments.
    for i in 0..doc_count {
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
    assert_eq!(stats_after.doc_count, doc_count as u64);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_with_invert_index_does_not_reuse_writing_segment_id() {
    let path = temp_dir("optimize_invert_lock");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 100) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("id", DataType::Int64)
                .with_index(IndexParams::Invert(InvertIndexParams::default()))
        )
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..doc_count)
        .map(|i| {
            let mut v = vec![0.0f32; 4];
            v[i % 4] = 1.0;
            Doc::new(format!("d{}", i)).set("emb", v).set("id", i as i64)
        })
        .collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    // Regression check: optimize should not conflict with the active writing segment's
    // invert-index RocksDB lock.
    col.optimize(OptimizeOptions::default()).unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, doc_count as u64);

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 3);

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
        group_count: 2,
        group_topk: 2,
    };

    let results = col.group_by_query(group_query).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].group_value, Value::String("A".to_string()));
    assert_eq!(results[1].group_value, Value::String("B".to_string()));

    assert_eq!(results[0].docs.len(), 2);
    assert_eq!(results[0].docs[0].pk, "d1");
    assert_eq!(results[0].docs[1].pk, "d2");

    assert_eq!(results[1].docs.len(), 2);
    assert_eq!(results[1].docs[0].pk, "d3");
    assert_eq!(results[1].docs[1].pk, "d4");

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

#[test]
fn test_reopen_preserves_invert_extended_wildcard_param() {
    let path = temp_dir("reopen_invert_ext_wc");
    let inv = InvertIndexParams {
        enable_range_optimization: false,
        enable_extended_wildcard: true,
    };

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("label", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(inv.clone())),
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.flush().unwrap();
        drop(col);
    }

    {
        let col = Collection::open(&path, CollectionOptions::default()).unwrap();
        let info = col.schema_info();
        let params = info
            .get_field("label")
            .and_then(|f| f.index_params.clone())
            .expect("label should have an index");
        let IndexParams::Invert(loaded) = params else {
            panic!("expected invert index params");
        };
        assert_eq!(loaded.enable_range_optimization, inv.enable_range_optimization);
        assert_eq!(loaded.enable_extended_wildcard, inv.enable_extended_wildcard);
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
        }),
        CreateIndexOptions::default(),
    ).unwrap();

    let q = VectorQuery::new("emb", {
        let mut v = vec![0.0f32; 8];
        v[0] = 1.0;
        v
    }, 3).with_params(QueryParams { ef: Some(50), n_probe: None, ..Default::default() });

    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    // Top result should be any of d0, d8, d16 — all have vector [1,0,0,0,0,0,0,0]
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(
        top_idx % 8, 0,
        "Expected a doc from the [1,0,...] cluster as top result, got {}",
        results[0].pk
    );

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

// ── IVF index ─────────────────────────────────────────────────────────────────

#[test]
fn test_ivf_index_search() {
    let path = temp_dir("ivf");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // IVF needs at least n_list docs; use n_list=4 with 20 docs
    let docs: Vec<Doc> = (0..20).map(|i| {
        let mut v = vec![0.0f32; 4];
        v[i % 4] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
    col.insert(docs).unwrap();

    col.create_index(
        "emb",
        IndexParams::Ivf(IvfIndexParams { n_list: 4, n_iters: 5, use_soar: false, l1_index: None, metric: MetricType::L2, quantize: Default::default() }),
        CreateIndexOptions::default(),
    ).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3)
        .with_params(QueryParams { ef: None, n_probe: Some(4), ..Default::default() });
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    // d0 and d4/d8/d12/d16 all have [1,0,0,0] — top result must be one of them
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(top_idx % 4, 0, "top result should be in the [1,0,0,0] cluster");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── bf_pks query restriction ─────────────────────────────────────────────────

#[test]
fn test_query_bf_pks_restricts_results() {
    let path = temp_dir("bf_pks");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("2").set("emb", vec![0.9f32, 0.0, 0.0, 0.0]),
        Doc::new("3").set("emb", vec![0.8f32, 0.0, 0.0, 0.0]),
    ]).unwrap();

    // Without bf_pks, pk "1" should be the nearest neighbor.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results[0].pk, "1");

    // With bf_pks, "1" must not appear even though it is the nearest.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3)
        .with_params(QueryParams {
            bf_pks: Some(vec!["2".to_string(), "3".to_string(), "999".to_string()]),
            ..Default::default()
        });
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert!(results.iter().all(|d| d.pk == "2" || d.pk == "3"));
    assert_ne!(results[0].pk, "1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_validation_rejects_bad_inputs() {
    let path = temp_dir("query_validate");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("sparse_emb", DataType::SparseFp32).with_dimension(1000));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // topk too large
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2000);
    assert!(col.query(q).is_err());

    // output_fields too large
    let many_fields: Vec<String> = (0..2000).map(|i| format!("f{}", i)).collect();
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1).with_output_fields(many_fields);
    assert!(col.query(q).is_err());

    // dense dimension mismatch
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0], 1);
    assert!(col.query(q).is_err());

    // sparse indices too large
    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 1);
    q.sparse_indices = (0..5000u32).collect();
    q.sparse_values = vec![1.0f32; 5000];
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Sparse vector query ───────────────────────────────────────────────────────

#[test]
fn test_sparse_vector_query() {
    let path = temp_dir("sparse");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("sparse_emb", DataType::SparseFp32).with_dimension(1000));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("sparse_emb", Value::SparseF32 {
            indices: vec![0, 5, 10],
            values: vec![1.0, 0.5, 0.3],
        }),
        Doc::new("d2").set("sparse_emb", Value::SparseF32 {
            indices: vec![1, 6, 100],
            values: vec![1.0, 0.5, 0.3],
        }),
        Doc::new("d3").set("sparse_emb", Value::SparseF32 {
            indices: vec![0, 5, 10],
            values: vec![0.8, 0.4, 0.2],
        }),
    ]).unwrap();

    // Sparse query matching d1 and d3 (indices 0, 5, 10)
    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
    q.sparse_indices = vec![0, 5, 10];
    q.sparse_values = vec![1.0, 0.5, 0.3];

    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    // d1 has the highest inner product with the query
    assert_eq!(results[0].pk, "d1");
    assert!(results.iter().all(|d| d.pk != "d2"), "d2 has no shared indices");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_sparse_f16_is_accepted_and_queryable() {
    let path = temp_dir("sparse_f16_insert");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("sparse_emb", DataType::SparseFp16)
                .with_index(IndexParams::FlatSparse(FlatIndexParams {
                    metric: MetricType::InnerProduct,
                    quantize: QuantizeType::Undefined,
                    column_major: false,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("sparse_emb", Value::SparseF16 {
            indices: vec![0, 5, 10],
            values: vec![
                f16::from_f32(1.0),
                f16::from_f32(0.5),
                f16::from_f32(0.3),
            ],
        }),
        Doc::new("d2").set("sparse_emb", Value::SparseF16 {
            indices: vec![1, 6, 100],
            values: vec![
                f16::from_f32(1.0),
                f16::from_f32(0.5),
                f16::from_f32(0.3),
            ],
        }),
    ])
    .unwrap();

    col.flush().unwrap();

    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
    q.sparse_indices = vec![0, 5, 10];
    q.sparse_values = vec![1.0, 0.5, 0.3];
    let results = col.query(q).unwrap();
    assert!(!results.is_empty());
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sparse_index_persisted_flat_fp16() {
    let path = temp_dir("sparse_idx_flat_fp16");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("sparse_emb", DataType::SparseFp32)
                .with_dimension(1000)
                .with_index(IndexParams::FlatSparse(FlatIndexParams {
                    metric: MetricType::InnerProduct,
                    quantize: QuantizeType::Fp16,
                    column_major: false,
                })),
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("sparse_emb", Value::SparseF32 {
                indices: vec![0, 5, 10],
                values: vec![1.0, 0.5, 0.3],
            }),
            Doc::new("d2").set("sparse_emb", Value::SparseF32 {
                indices: vec![1, 6, 100],
                values: vec![1.0, 0.5, 0.3],
            }),
            Doc::new("d3").set("sparse_emb", Value::SparseF32 {
                indices: vec![0, 5, 10],
                values: vec![0.8, 0.4, 0.2],
            }),
        ]).unwrap();

        // Flush to persisted segments; sparse vectors must remain queryable and
        // the sparse index must build/load successfully.
        col.flush().unwrap();

        let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
        q.sparse_indices = vec![0, 5, 10];
        q.sparse_values = vec![1.0, 0.5, 0.3];

        let results = col.query(q).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].pk, "d1");
        assert!(results.iter().all(|d| d.pk != "d2"));
    }

    // Reopen: index must reload and queries must still work.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let mut q = VectorQuery::new("sparse_emb", Vec::new(), 2);
    q.sparse_indices = vec![0, 5, 10];
    q.sparse_values = vec![1.0, 0.5, 0.3];
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Invert index ──────────────────────────────────────────────────────────────

#[test]
fn test_invert_index_filter() {
    let path = temp_dir("invert");
    // Invert index is declared in schema (built inline during insert), not via create_index
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("category", DataType::String)
                .with_index(IndexParams::Invert(InvertIndexParams::default()))
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set("category", "science"),
        Doc::new("d2").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set("category", "art"),
        Doc::new("d3").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]).set("category", "science"),
    ]).unwrap();

    // Filter-based query should work correctly with invert index
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("category = 'science'");
    let results = col.query(q).unwrap();

    assert!(!results.is_empty());
    for doc in &results {
        assert_eq!(doc.get_str("category").unwrap(), "science");
    }
    assert!(results.iter().all(|d| d.pk != "d2"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Read-only mode ────────────────────────────────────────────────────────────

#[test]
fn test_read_only_rejects_mutations() {
    let path = temp_dir("readonly");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")]).unwrap();
        col.flush().unwrap();
    }

    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
    };
    let col = Collection::open(&path, opts).unwrap();

    // All mutating operations should fail
    assert!(col.insert(vec![make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b")]).is_err());
    assert!(col.delete(vec!["d1".to_string()]).is_err());
    assert!(col.flush().is_err());

    // Reads should work fine
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_read_only_allows_multiple_open() {
    let path = temp_dir("readonly_multi_open");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")]).unwrap();
        col.flush().unwrap();
    }

    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
    };
    let col1 = Collection::open(&path, opts.clone()).unwrap();
    let col2 = Collection::open(&path, opts).unwrap();

    let s1 = col1.stats().unwrap();
    let s2 = col2.stats().unwrap();
    assert_eq!(s1.doc_count, 1);
    assert_eq!(s2.doc_count, 1);

    drop(col2);
    drop(col1);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_read_only_allows_multiple_open_with_invert_index() {
    let path = temp_dir("readonly_multi_open_invert");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("id", DataType::Int64)
                .with_index(IndexParams::Invert(InvertIndexParams::default()))
        );

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            Doc::new("d1").set("id", 1_i64).set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
            Doc::new("d2").set("id", 2_i64).set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        ]).unwrap();
        col.flush().unwrap();
    }

    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
    };

    let col1 = Collection::open(&path, opts.clone()).unwrap();
    let col2 = Collection::open(&path, opts).unwrap();

    let s1 = col1.stats().unwrap();
    let s2 = col2.stats().unwrap();
    assert_eq!(s1.doc_count, 2);
    assert_eq!(s2.doc_count, 2);

    drop(col2);
    drop(col1);
    std::fs::remove_dir_all(&path).ok();
}

// ── WAL crash recovery ────────────────────────────────────────────────────────

#[test]
fn test_wal_crash_recovery() {
    let path = temp_dir("wal_recovery");
    let schema = basic_schema(4);

    // Insert without flushing — data lives only in the WAL
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
            make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
        ]).unwrap();
        // Drop without flush — simulates a crash
    }

    // Reopen — WAL should be replayed
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 2, "WAL replay should restore all docs");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2, "both WAL-recovered docs should be queryable");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_legacy_wal_log_is_migrated_and_replayed() {
    let path = temp_dir("legacy_wal_migrate");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
            .unwrap();
        // Drop without flush — simulates a crash.
    }

    // Simulate older Finch which used a single `wal.log`.
    let wal0 = path.join("wal_0.log");
    let legacy = path.join("wal.log");
    std::fs::rename(&wal0, &legacy).unwrap();

    // Reopen — should migrate wal.log -> wal_0.log and replay it.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);
    assert!(col.fetch(vec!["d1".to_string()]).unwrap().contains_key("d1"));

    // Ensure the migrated filename exists (migration happened).
    assert!(path.join("wal_0.log").exists());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_wal_versioning_ignores_old_wal_files() {
    use serde::Serialize;

    #[derive(Serialize)]
    enum TestWalOp {
        Insert,
    }

    #[derive(Serialize)]
    struct TestWalEntry {
        op: TestWalOp,
        doc_id: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        prev_doc_id: Option<u64>,
        pk: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        doc: Option<Doc>,
    }

    let path = temp_dir("wal_versioned_ignore");
    let schema = basic_schema(4);

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
            .unwrap();
        col.flush().unwrap();
    }

    // After flush, the active writing-segment id advances and Finch will replay
    // only that WAL file. A stale `wal_0.log` should not be replayed.
    let stale = TestWalEntry {
        op: TestWalOp::Insert,
        doc_id: 1,
        prev_doc_id: None,
        pk: "d2".to_string(),
        doc: Some(make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b")),
    };
    let stale_json = serde_json::to_string(&stale).unwrap();
    std::fs::write(path.join("wal_0.log"), format!("{}\n", stale_json)).unwrap();

    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);
    assert!(!col.fetch(vec!["d2".to_string()]).unwrap().contains_key("d2"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_wal_replay_rebuilds_id_map_if_missing() {
    let path = temp_dir("wal_rebuild_idmap");
    let schema = basic_schema(4);

    // Insert without flushing — data lives only in the WAL.
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
            .unwrap();
        // Drop without flush — simulates a crash.
    }

    // Simulate missing/corrupted id_map state on disk.
    let _ = std::fs::remove_dir_all(path.join("id_map"));

    // Reopen — WAL replay should restore both docs and PK->doc_id mapping.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert!(fetched.contains_key("d1"), "fetch must succeed after WAL replay rebuilds id_map");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_wal_replay_applies_update_tombstone_and_pk_remap() {
    let path = temp_dir("wal_update_tombstone");
    let schema = basic_schema(4);

    // Insert then update without flushing — both ops live only in the WAL.
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "old")])
            .unwrap();
        col.update(vec![Doc::new("d1").set("label", "new")]).unwrap();
        // Drop without flush — simulates a crash.
    }

    // Reopen — WAL should replay insert + update, remap PK to the new doc_id,
    // and tombstone the old doc_id so it never surfaces in queries.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 1);

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert_eq!(fetched.get("d1").and_then(|d| d.get_str("label")), Some("new"));

    let q_old = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 5).with_filter("label = 'old'");
    let got_old = col.query(q_old).unwrap();
    assert!(got_old.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Query correctness after optimize + index ──────────────────────────────────

#[test]
fn test_query_after_optimize_with_index() {
    let path = temp_dir("opt_index");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 200) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..doc_count).map(|i| {
        let mut v = vec![0.0f32; 4];
        v[i % 4] = 1.0;
        Doc::new(format!("d{}", i)).set("emb", v)
    }).collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();

    col.optimize(OptimizeOptions::default()).unwrap();

    // All docs should still be present and correct after merge
    assert_eq!(col.stats().unwrap().doc_count, doc_count as u64);

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 3);
    let top_idx: usize = results[0].pk[1..].parse().unwrap();
    assert_eq!(top_idx % 4, 0, "top result should be in the [1,0,0,0] cluster");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── create_and_open rejects read_only ─────────────────────────────────────────

#[test]
fn test_create_and_open_rejects_read_only() {
    let path = temp_dir("create_readonly");
    let schema = basic_schema(4);
    let opts = CollectionOptions {
        read_only: true,
        enable_mmap: false,
        max_buffer_size: CollectionOptions::DEFAULT_MAX_BUFFER_SIZE,
    };
    assert!(
        Collection::create_and_open(&path, schema, opts).is_err(),
        "create_and_open with read_only=true must be rejected"
    );
}

// ── drop_index ────────────────────────────────────────────────────────────────

#[test]
fn test_drop_index() {
    let path = temp_dir("drop_idx");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
    ]).unwrap();

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();

    // Drop the index
    col.drop_index("emb").unwrap();

    // Schema should have no index_params for emb
    let info = col.schema_info();
    assert!(
        info.get_field("emb").map(|f| f.index_params.is_none()).unwrap_or(false),
        "index_params should be cleared after drop_index"
    );

    // Query should still work (brute-force fallback)
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    // Dropping a non-indexed field is a no-op
    assert!(col.drop_index("emb").is_ok());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_invert_index_keeps_filter_correctness() {
    let path = temp_dir("drop_invert_idx");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(
            FieldSchema::new("id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("id", 1i64),
        Doc::new("d2")
            .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
            .set("id", 2i64),
        Doc::new("d3")
            .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
            .set("id", 3i64),
    ])
    .unwrap();

    // Make sure docs are persisted so we exercise persisted-segment filter paths.
    col.flush().unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("id >= 2");
    let results = col.query(q).unwrap();
    let pks: std::collections::HashSet<_> = results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(pks.len(), 2);
    assert!(pks.contains("d2"));
    assert!(pks.contains("d3"));

    // Drop invert index and ensure correctness is preserved (scan fallback).
    col.drop_index("id").unwrap();
    let info = col.schema_info();
    assert!(
        info.get_field("id").map(|f| f.index_params.is_none()).unwrap_or(false),
        "invert index_params should be cleared after drop_index"
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("id >= 2");
    let results = col.query(q).unwrap();
    let pks: std::collections::HashSet<_> = results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(pks.len(), 2);
    assert!(pks.contains("d2"));
    assert!(pks.contains("d3"));

    // Ensure on-disk invert dirs are removed.
    for ent in std::fs::read_dir(&path).unwrap() {
        let ent = ent.unwrap();
        let name = ent.file_name().to_string_lossy().to_string();
        if !name.starts_with("seg_") {
            continue;
        }
        assert!(
            !ent.path().join("id_invert").exists(),
            "drop_index should remove seg_*/id_invert"
        );
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_drop_index_persists_across_reopen() {
    let path = temp_dir("drop_idx_reopen");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
            Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        ]).unwrap();

        col.create_index(
            "emb",
            IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
            CreateIndexOptions::default(),
        ).unwrap();

        col.drop_index("emb").unwrap();
    }

    // Reopen: index must remain dropped.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    let info = col.schema_info();
    assert!(
        info.get_field("emb").map(|f| f.index_params.is_none()).unwrap_or(false),
        "index_params should remain cleared after reopen"
    );

    // On-disk index dirs should be gone too.
    for ent in std::fs::read_dir(&path).unwrap() {
        let ent = ent.unwrap();
        let name = ent.file_name().to_string_lossy().to_string();
        if !name.starts_with("seg_") { continue; }
        let idx_dir = ent.path().join("idx_emb");
        assert!(!idx_dir.exists(), "idx_emb must not exist after drop_index");
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_create_index_rebuild_semantics() {
    let path = temp_dir("create_idx_rebuild");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]),
    ]).unwrap();

    // Initial index: FLAT.
    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams { metric: MetricType::L2, quantize: Default::default(), column_major: false }),
        CreateIndexOptions::default(),
    ).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Flat(_))
    ));

    // Attempt to change index type without rebuild: should be a no-op.
    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2)),
        CreateIndexOptions::default(),
    ).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Flat(_))
    ));

    // Now rebuild with HNSW.
    col.create_index(
        "emb",
        IndexParams::Hnsw(HnswIndexParams::new(MetricType::L2)),
        CreateIndexOptions { rebuild: true, concurrency: None },
    ).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Hnsw(_))
    ));

    // Query still works post-rebuild.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d1");

    drop(col);

    // Reopen preserves index params.
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert!(matches!(
        col.schema_info().get_field("emb").and_then(|f| f.index_params.clone()),
        Some(IndexParams::Hnsw(_))
    ));

    // is_linear should still allow brute-force fallback even if index exists.
    let mut qp = QueryParams::default();
    qp.is_linear = Some(true);
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 1).with_params(qp);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── WAL delete replay syncs version ──────────────────────────────────────────

#[test]
fn test_wal_delete_replay_syncs_version() {
    let path = temp_dir("wal_del_replay");
    let schema = basic_schema(4);

    // Insert, flush to persisted, then delete without flushing — delete lives only in WAL
    {
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
            make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
            make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "c"),
        ]).unwrap();
        col.flush().unwrap();
        col.delete(vec!["d2".to_string()]).unwrap();
        // Drop without flushing — d2's delete is in the WAL
    }

    // Reopen — WAL replay must restore the delete
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(col.stats().unwrap().doc_count, 2, "deleted doc should not count");

    let q = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert!(results.iter().all(|d| d.pk != "d2"), "d2 must not appear after WAL delete replay");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Index auto-built on flush (no explicit create_index) ─────────────────────

#[test]
fn test_index_auto_built_on_flush() {
    let path = temp_dir("auto_idx");
    // Schema has no explicit index params — assign_default_index_params adds Flat
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
    ]).unwrap();

    // Flush — should auto-build Flat index from default schema params
    col.flush().unwrap();

    // Schema should record the default index params
    let info = col.schema_info();
    assert!(
        info.get_field("emb").map(|f| f.index_params.is_some()).unwrap_or(false),
        "default index params should be present after create"
    );

    // Query should work correctly from the persisted segment
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Default index params assigned at create time ──────────────────────────────

#[test]
fn test_default_index_params_assigned() {
    let path = temp_dir("default_params");
    // No explicit index params in schema
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let info = col.schema_info();

    // Vector field should have default Flat params assigned
    let emb = info.get_field("emb").expect("emb field missing");
    assert!(emb.index_params.is_some(), "vector field should get default index params");
    match emb.index_params.as_ref().unwrap() {
        IndexParams::Flat(p) => {
            assert_eq!(
                p.metric,
                MetricType::InnerProduct,
                "default dense Flat metric should be InnerProduct"
            );
        }
        _ => panic!("default index for dense vector should be Flat"),
    }

    // Scalar field should have no index params
    let label = info.get_field("label").expect("label field missing");
    assert!(label.index_params.is_none(), "scalar field should not get default index params");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── alter_column rejects duplicate field name ─────────────────────────────────

#[test]
fn test_alter_column_rejects_duplicate_name() {
    let path = temp_dir("alter_dup");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Renaming "label" to "emb" should fail since "emb" already exists
    let result = col.alter_column("label", Some("emb"), AlterColumnOptions::default());
    assert!(result.is_err(), "renaming to an existing field name should fail");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── Initial delete snapshot parity ────────────────────────────────────────────

#[test]
fn test_create_writes_initial_delete_0_bitmap() {
    let path = temp_dir("delete0_init");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    assert!(
        path.join("delete_0.bitmap").exists(),
        "create_and_open should persist initial delete_0.bitmap"
    );
    assert!(
        !path.join("delete_1.bitmap").exists(),
        "create_and_open should not advance delete suffix to 1"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

// ── max_buffer_size rotation parity ───────────────────────────────────────────

#[test]
fn test_max_buffer_size_triggers_rotation() {
    let path = temp_dir("max_buffer_rotate");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(1_000_000);

    let opts = CollectionOptions {
        read_only: false,
        enable_mmap: false,
        max_buffer_size: 1,
    };
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
    ]).unwrap();

    let stats = col.stats().unwrap();
    assert!(
        stats.segment_count >= 2,
        "small max_buffer_size should force writing segment rotation"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_target_segment_size_and_concurrency() {
    let path = temp_dir("opt_target_and_concurrency");
    let doc_count = (MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD + 200) as usize;
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let docs: Vec<Doc> = (0..doc_count)
        .map(|i| {
            let mut v = vec![0.0f32; 4];
            v[i % 4] = 1.0;
            Doc::new(format!("d{}", i)).set("emb", v)
        })
        .collect();
    for chunk in docs.chunks(1024) {
        col.insert(chunk.to_vec()).unwrap();
    }

    // Very small target forces optimize to emit multiple output segments.
    col.optimize(OptimizeOptions {
        target_segment_size: Some(1),
        concurrency: Some(2),
        ..Default::default()
    }).unwrap();

    let stats = col.stats().unwrap();
    assert_eq!(stats.doc_count, doc_count as u64);
    assert!(
        stats.segment_count > 2,
        "target_segment_size should split optimized output into multiple segments"
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 3);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_create_index_with_concurrency_option() {
    let path = temp_dir("create_index_concurrency");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_max_docs_per_segment(MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]),
        Doc::new("d2").set("emb", vec![0.0f32, 1.0, 0.0, 0.0]),
        Doc::new("d3").set("emb", vec![0.0f32, 0.0, 1.0, 0.0]),
        Doc::new("d4").set("emb", vec![0.0f32, 0.0, 0.0, 1.0]),
    ]).unwrap();

    col.create_index(
        "emb",
        IndexParams::Flat(FlatIndexParams {
            metric: MetricType::InnerProduct,
            quantize: QuantizeType::Undefined,
            column_major: false,
        }),
        CreateIndexOptions {
            rebuild: true,
            concurrency: Some(2),
        },
    ).unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
    let results = col.query(q).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].pk, "d1");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
