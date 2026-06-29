mod common;
use common::*;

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
    ])
    .unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("label = 'cat'");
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
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("score", 10.0f32),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("score", 5.0f32),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("score", 2.0f32),
    ])
    .unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("score > 4.0");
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
fn test_query_radius_filters_results_like_reference() {
    let path = temp_dir("query_radius");
    let schema = CollectionSchema::new("test").with_field(
        FieldSchema::new("emb", DataType::VectorFp32)
            .with_dimension(1)
            .with_index(IndexParams::Flat(FlatIndexParams {
                metric: MetricType::L2,
                quantize: QuantizeType::Undefined,
                column_major: false,
            })),
    );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("a").set("emb", vec![0.0f32]),
        Doc::new("b").set("emb", vec![0.4f32]), // dist=0.16 from query [0]
        Doc::new("c").set("emb", vec![0.6f32]), // dist=0.36
        Doc::new("d").set("emb", vec![1.0f32]), // dist=1.0
    ])
    .unwrap();

    let mut qp = QueryParams::default();
    qp.radius = Some(0.25); // include only dist <= 0.25 => {a,b}

    let q = VectorQuery::new("emb", vec![0.0f32], 10).with_params(qp);
    let mut pks: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
    pks.sort();
    assert_eq!(pks, vec!["a".to_string(), "b".to_string()]);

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
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("score", 10.0f32)
            .set("label", "good"),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("score", 10.0f32)
            .set("label", "bad"),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("score", 2.0f32)
            .set("label", "good"),
    ])
    .unwrap();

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
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("rank", 1i32),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("rank", 2i32),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("rank", 3i32),
        Doc::new("d")
            .set("emb", vec![0.7f32, 0.3, 0.0, 0.0])
            .set("rank", 4i32),
    ])
    .unwrap();

    let q_in = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank IN (1, 3)");
    let in_results = col.query(q_in).unwrap();
    assert_eq!(in_results.len(), 2);
    for doc in &in_results {
        let rank = doc.get_f32("rank").unwrap().unwrap() as i32;
        assert!(rank == 1 || rank == 3, "rank {} must match IN list", rank);
    }

    let q_not_in =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank NOT IN (1, 3)");
    let not_in_results = col.query(q_not_in).unwrap();
    assert_eq!(not_in_results.len(), 2);
    for doc in &not_in_results {
        let rank = doc.get_f32("rank").unwrap().unwrap() as i32;
        assert!(
            rank == 2 || rank == 4,
            "rank {} must be excluded from IN list",
            rank
        );
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_unknown_field_errors() {
    let path = temp_dir("filter_unknown_field");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "x")])
        .unwrap();

    let q =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("nonexistent_field = 5");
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
fn test_query_invalid_filter_parse_errors_are_wrapped_like_reference() {
    let path = temp_dir("filter_parse_error_wrapped");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("age", DataType::Int32));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("age", 1i32)])
        .unwrap();

    // invalid filter strings fail parsing with `Invalid filter: ...`.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("age =");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("Invalid filter:"),
        "got: {}",
        err.message
    );
    assert!(err.message.contains("syntax error"), "got: {}", err.message);

    // delete_by_filter uses the same wrapper.
    let err = col.delete_by_filter("age =").unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("Invalid filter:"),
        "got: {}",
        err.message
    );
    assert!(err.message.contains("syntax error"), "got: {}", err.message);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_sql_standard_quote_doubling_is_rejected_like_reference() {
    let path = temp_dir("filter_quote_doubling_rejected");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32])
        .set("name", "it's")])
        .unwrap();

    // reference lexer parity: 'it''s' is not a valid string literal (only backslash escaping).
    let q = VectorQuery::new("emb", vec![1.0], 10).with_filter("name = 'it''s'");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("Invalid filter:"),
        "got: {}",
        err.message
    );
    assert!(err.message.contains("syntax error"), "got: {}", err.message);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_comments_are_ignored_like_reference() {
    let path = temp_dir("filter_comments_ignored");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("age", DataType::Int32))
        .with_field(FieldSchema::new("name", DataType::String));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("d1")
            .set("emb", vec![1.0f32])
            .set("age", 1i32)
            .set("name", "x"),
        Doc::new("d2")
            .set("emb", vec![1.0f32])
            .set("age", 2i32)
            .set("name", "y"),
    ])
    .unwrap();

    // reference lexer parity: comments are ignored; unsupported tokens inside comments must not
    // trigger filter parse failures.
    let q = VectorQuery::new("emb", vec![1.0], 10)
        .with_filter("age = 1 -- comment includes == and `backticks`\nAND name = 'x'");
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "d1");

    let q = VectorQuery::new("emb", vec![1.0], 10)
        .with_filter("age = 2 /* comment includes == and `backticks` */ AND name = 'y'");
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "d2");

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
        .set("score", 10.0f32)])
        .unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("score = 'high'");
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
fn test_query_invalid_filter_integer_fields_reject_float_literals_like_reference() {
    let path = temp_dir("filter_int_reject_float");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("age", DataType::Uint32))
        .with_field(FieldSchema::new("nums", DataType::ArrayInt32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("age", 1u32)
        .set("nums", vec![1i32, 2, 3])])
        .unwrap();

    // reference rejects float literals for integer fields.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("age = 1.1");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("age IN (1.1, 2, 3)");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    let q =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("nums contain_any (1.1)");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("incompatible") || err.message.contains("type mismatch"),
        "expected type-mismatch error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_invalid_filter_bool_op_errors() {
    let path = temp_dir("filter_bool_op");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("flag", DataType::Bool));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("d1")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("flag", true)])
        .unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("flag > true");
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(
        err.message.contains("bool type") || err.message.contains("bool"),
        "expected bool-op error, got: {}",
        err.message
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_bool_in_list_is_supported_like_reference() {
    let path = temp_dir("filter_bool_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("flag", DataType::Bool));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("t")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("flag", true),
        Doc::new("f")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("flag", false),
        Doc::new("n").set("emb", vec![0.8f32, 0.2, 0.0, 0.0]), // missing flag => NULL
    ])
    .unwrap();

    // SQL-ish parity: `x IN (true,false)` behaves like `x IS NOT NULL`.
    let q =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("flag IN (true, false)");
    let results = col.query(q).unwrap();
    let pks: std::collections::HashSet<_> = results.into_iter().map(|d| d.pk.clone()).collect();
    assert!(pks.contains("t"));
    assert!(pks.contains("f"));
    assert!(!pks.contains("n"));

    // NULL does not match NOT IN.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("flag NOT IN (true, false)");
    let results = col.query(q).unwrap();
    assert!(results.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_binary_and_array_binary_filters_accept_string_literals_like_reference() {
    let path = temp_dir("filter_binary_literals");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("blob", DataType::Binary))
        .with_field(FieldSchema::new("blobs", DataType::ArrayBinary));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("blob", Value::Bytes(b"abc".to_vec()))
            .set(
                "blobs",
                Value::ArrayBinary(vec![b"red".to_vec(), b"blue".to_vec()]),
            ),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("blob", Value::Bytes(b"xyz".to_vec()))
            .set("blobs", Value::ArrayBinary(vec![b"green".to_vec()])),
    ])
    .unwrap();

    // BINARY/ARRAY_BINARY use string literals in filters (treated as raw bytes).
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blob = 'abc'");
    let r = col.query(q).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].pk, "a");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("blobs contain_any ('blue')");
    let r = col.query(q).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].pk, "a");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("blobs contain_all ('red', 'blue')");
    let r = col.query(q).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].pk, "a");

    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
        .with_filter("blobs contain_any ('missing')");
    let r = col.query(q).unwrap();
    assert!(r.is_empty());

    // `IN (...)` list-values are only supported for string/numeric/bool,
    // not for BINARY.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("blob IN ('abc')");
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_binary_fields_accept_string_values_on_write_and_round_trip() {
    let path = temp_dir("binary_write_round_trip");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("blob", DataType::Binary))
        .with_field(FieldSchema::new("blobs", DataType::ArrayBinary));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // BINARY/ARRAY_BINARY setters accept string payloads.
    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("blob", "abc")
        .set(
            "blobs",
            Value::ArrayString(vec!["red".into(), "blue".into()]),
        )])
    .unwrap();

    fn assert_round_trip(col: &Collection) {
        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
            .with_output_fields(vec!["blob".into(), "blobs".into()]);
        let r = col.query(q).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].pk, "a");
        match r[0].fields.get("blob") {
            Some(Value::Bytes(b)) => assert_eq!(b.as_slice(), b"abc"),
            other => panic!("expected blob bytes, got: {:?}", other),
        }
        match r[0].fields.get("blobs") {
            Some(Value::ArrayBinary(items)) => {
                let as_slices: Vec<&[u8]> = items.iter().map(|v| v.as_slice()).collect();
                assert_eq!(as_slices, vec![b"red".as_slice(), b"blue".as_slice()]);
            }
            other => panic!("expected blobs array_binary, got: {:?}", other),
        }
    }

    assert_round_trip(&col);
    col.flush().unwrap();
    assert_round_trip(&col);

    drop(col);
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_round_trip(&col);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_like_semantics_match_reference() {
    use finch_types::{IndexParams, InvertIndexParams};

    let path = temp_dir("filter_only_like");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams {
                    enable_range_optimization: false,
                    enable_extended_wildcard: false,
                })),
        )
        .with_field(
            FieldSchema::new("extended_invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams {
                    enable_range_optimization: false,
                    enable_extended_wildcard: true,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut name = String::from("user-");
        if (5000..8000).contains(&i) {
            name.push('%');
        } else if i >= 8000 {
            name.push('_');
        }
        name.push_str(&(i % 100).to_string());

        Doc::new(format!("pk_{i}"))
            .set("name", name.clone())
            .set("invert_name", name.clone())
            .set("extended_invert_name", name)
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }

    // Force persisted path (reference tests run against persisted segments).
    col.flush().unwrap();

    // LIKE '%' matches all.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE '%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        assert_eq!(docs[i as usize].pk, format!("pk_{i}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE '%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        assert_eq!(docs[i as usize].pk, format!("pk_{i}"));
    }

    // Prefix: user-22% matches only docs with name "user-22..." (i < 5000).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE 'user-22%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Invert prefix like: should behave identically (and can be pushed down).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE 'user-22%'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Suffix: '%ser-22'
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE '%ser-22'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Not-extended invert suffix like: should still behave correctly (but may run as forward).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE '%ser-22'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Extended invert suffix like: can be pushed down.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("extended_invert_name LIKE '%ser-22'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Middle: 'user%2' => last digit 2 (topk=200).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE 'user%2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = i * 10 + 2;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("extended_invert_name LIKE 'user%2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = i * 10 + 2;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // UnderScore: 'user-_2' => i < 5000, 2-digit suffix, last digit 2.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name LIKE 'user-_2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected_id = 0u64;
    for doc in docs.iter() {
        while expected_id < 5000 && (expected_id % 100 % 10 != 2 || expected_id % 100 < 10) {
            expected_id += 1;
        }
        assert!(
            expected_id < 5000,
            "expected more matches before doc_id 5000"
        );
        assert_eq!(doc.pk, format!("pk_{expected_id}"));
        expected_id += 1;
    }

    // Invert UnderScore: should still behave correctly (but may run as forward).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name LIKE 'user-_2'")
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected_id = 0u64;
    for doc in docs.iter() {
        while expected_id < 5000 && (expected_id % 100 % 10 != 2 || expected_id % 100 < 10) {
            expected_id += 1;
        }
        assert!(
            expected_id < 5000,
            "expected more matches before doc_id 5000"
        );
        assert_eq!(doc.pk, format!("pk_{expected_id}"));
        expected_id += 1;
    }

    // Escape percent: user-\%% matches doc_ids [5000..5200).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"name LIKE 'user-\%%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 5000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name LIKE 'user-\%%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 5000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // Escape underscore: user-\_% matches doc_ids [8000..8200).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"name LIKE 'user-\_%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 8000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name LIKE 'user-\_%'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for i in 0..200u64 {
        let id = 8000 + i;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // No wildcard: runs as equality (invert_name like 'user-22').
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name LIKE 'user-22'"#)
        .with_output_fields(vec!["name".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for i in 0..50u64 {
        let id = i * 100 + 22;
        assert_eq!(docs[i as usize].pk, format!("pk_{id}"));
    }

    // upstream SQL grammar does not support `NOT LIKE`.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name NOT LIKE '%'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_unsupported_sql_constructs_are_syntax_errors_like_reference() {
    let path = temp_dir("filter_unsupported_sql_constructs");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String))
        .with_field(FieldSchema::new("age", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // BETWEEN is not part of the filter grammar.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("age BETWEEN 1 AND 2")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // string concatenation operator `||` is not part of the filter grammar.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("name = 'a' || 'b'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // compound identifiers (with dot) are rejected.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("t.name = 'x'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // identifier quoting is not supported.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("`name` = 'x'")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    // `==` is not a valid equality operator.
    let q = VectorQuery::new("", vec![], 10)
        .with_filter("age == 1")
        .with_output_fields(vec![]);
    let err = col.query(q).unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument);
    assert!(err.message.contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_contain_all_semantics_match_reference() {
    let path = temp_dir("filter_only_contain_all");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("str_array", DataType::ArrayString))
        .with_field(FieldSchema::new("i32_array", DataType::ArrayInt32))
        .with_field(FieldSchema::new("i64_array", DataType::ArrayInt64))
        .with_field(FieldSchema::new("u32_array", DataType::ArrayUint32))
        .with_field(FieldSchema::new("u64_array", DataType::ArrayUint64))
        .with_field(FieldSchema::new("fp32_array", DataType::ArrayFp32))
        .with_field(FieldSchema::new("fp64_array", DataType::ArrayFp64));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let size = (i % 100) as u32;
        let mut doc = Doc::new(format!("pk_{i}"));
        if size > 0 {
            let i32_arr: Vec<i32> = (1..=size).map(|x| x as i32).collect();
            let i64_arr: Vec<i64> = (1..=size).map(|x| x as i64).collect();
            let u32_arr: Vec<u32> = (1..=size).collect();
            let u64_arr: Vec<u64> = (1..=size).map(|x| x as u64).collect();
            let f32_arr: Vec<f32> = (1..=size).map(|x| x as f32).collect();
            let f64_arr: Vec<f64> = (1..=size).map(|x| x as f64).collect();
            let str_arr: Vec<String> = (1..=size).map(|x| format!("name{x}")).collect();

            doc = doc
                .set("str_array", Value::ArrayString(str_arr))
                .set("i32_array", Value::ArrayI32(i32_arr))
                .set("i64_array", Value::ArrayI64(i64_arr))
                .set("u32_array", Value::ArrayU32(u32_arr))
                .set("u64_array", Value::ArrayU64(u64_arr))
                .set("fp32_array", Value::ArrayF32(f32_arr))
                .set("fp64_array", Value::ArrayF64(f64_arr));
        }
        doc
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    fn assert_threshold_filter(col: &Collection, filter: String, start: u64, threshold: u64) {
        let q = VectorQuery::new("", vec![], 200)
            .with_filter(filter)
            .with_output_fields(vec![]);
        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 200);

        let mut i = start;
        for doc in docs.iter() {
            assert_eq!(doc.pk, format!("pk_{i}"));
            i += 1;
            while i % 100 < threshold {
                i += 1;
            }
        }
    }

    // contain_all (1..32): first 200 doc_ids in order where `doc_id % 100 >= 32`.
    let mut list_1_32 = String::new();
    for i in 1..=32 {
        if i > 1 {
            list_1_32.push_str(", ");
        }
        list_1_32.push_str(&i.to_string());
    }
    assert_threshold_filter(&col, format!("i32_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("i64_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("u32_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(&col, format!("u64_array contain_all ({list_1_32})"), 32, 32);
    assert_threshold_filter(
        &col,
        format!("fp32_array contain_all ({list_1_32})"),
        32,
        32,
    );
    assert_threshold_filter(
        &col,
        format!("fp64_array contain_all ({list_1_32})"),
        32,
        32,
    );
    {
        let mut list = String::new();
        for i in 1..=32 {
            if i > 1 {
                list.push_str(", ");
            }
            list.push_str(&format!("'name{i}'"));
        }
        assert_threshold_filter(&col, format!("str_array contain_all ({list})"), 32, 32);
    }

    // contain_any (98,99,100): first 200 doc_ids where `doc_id % 100 >= 98`.
    assert_threshold_filter(
        &col,
        "i32_array contain_any (98,99,100)".to_string(),
        98,
        98,
    );
    assert_threshold_filter(
        &col,
        "i64_array contain_any (98,99,100)".to_string(),
        98,
        98,
    );
    assert_threshold_filter(
        &col,
        "u32_array contain_any (98,99,100)".to_string(),
        98,
        98,
    );
    assert_threshold_filter(
        &col,
        "u64_array contain_any (98,99,100)".to_string(),
        98,
        98,
    );
    assert_threshold_filter(
        &col,
        "fp32_array contain_any (98,99,100)".to_string(),
        98,
        98,
    );
    assert_threshold_filter(
        &col,
        "fp64_array contain_any (98,99,100)".to_string(),
        98,
        98,
    );
    assert_threshold_filter(
        &col,
        "str_array contain_any ('name98','name99','name100')".to_string(),
        98,
        98,
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_numeric_literals_are_normalized_no_f64_rounding() {
    let path = temp_dir("filter_normalize_u64");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("x", DataType::Uint64));
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Values around 2^53 to catch precision loss when comparing via f64.
    let a = 9_007_199_254_740_992u64; // 2^53
    let b = 9_007_199_254_740_993u64; // 2^53 + 1 (not exactly representable in f64)
    let c = 9_007_199_254_740_994u64;

    let statuses = col
        .insert(vec![
            Doc::new("a").set("x", a),
            Doc::new("b").set("x", b),
            Doc::new("c").set("x", c),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    fn pks(col: &Collection, filter: &str) -> Vec<String> {
        let q = VectorQuery::new("", vec![], 10)
            .with_filter(filter)
            .with_output_fields(vec![]);
        let mut out: Vec<String> = col.query(q).unwrap().iter().map(|d| d.pk.clone()).collect();
        out.sort();
        out
    }

    assert_eq!(pks(&col, "x = 9007199254740993"), vec!["b".to_string()]);

    col.flush().unwrap();
    assert_eq!(pks(&col, "x = 9007199254740993"), vec!["b".to_string()]);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_is_null_semantics_match_reference() {
    use finch_types::{IndexParams, InvertIndexParams};

    let path = temp_dir("filter_only_is_null");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("age", DataType::Int32).not_null())
        .with_field(
            FieldSchema::new("optional_age", DataType::Int32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut doc = Doc::new(format!("pk_{i}")).set("age", (i % 100) as i32);
        if i % 100 != 0 {
            doc = doc.set("optional_age", (i % 100) as i32);
        }
        doc
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // `optional_age IS NULL` matches doc_ids 0, 100, 200, ...
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("optional_age IS NULL")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // `optional_age IS NOT NULL` skips multiples of 100.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("optional_age IS NOT NULL")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected_id = 0u64;
    for doc in docs.iter() {
        expected_id += 1;
        if expected_id % 100 == 0 {
            expected_id += 1;
        }
        assert_eq!(doc.pk, format!("pk_{expected_id}"));
    }

    // Non-nullable `age` should never be null.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("age IS NULL")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert!(docs.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_str_in_and_not_in_semantics_match_reference() {
    let path = temp_dir("filter_only_str_in_not_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(FieldSchema::new("name", DataType::String).not_null());

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("name", format!("user_{}", i % 100))
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // reference ForwardRecallTest.StrIn
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    // reference ForwardRecallTest.StrNotIn
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_invert_str_in_and_not_in_semantics_match_reference() {
    let path = temp_dir("filter_only_invert_str_in_not_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams {
                    enable_range_optimization: false,
                    enable_extended_wildcard: false,
                })),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_name", format!("user_{}", i % 100))
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // reference InvertRecallTest.StrIn / StrNotIn (behavior mirrors forward path).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_double_quoted_strings_work() {
    let path = temp_dir("filter_only_double_quote");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("name", DataType::String).not_null());

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("pk_0").set("name", "user_0"),
        Doc::new("pk_1").set("name", "user_1"),
        Doc::new("pk_2").set("name", "user_2"),
        Doc::new("pk_3").set("name", "user_3"),
    ])
    .unwrap();
    col.flush().unwrap();

    let q = VectorQuery::new("", vec![], 10)
        .with_filter(r#"name IN ("user_1", "user_3")"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    let got: std::collections::HashSet<_> = docs.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(got.len(), 2);
    assert!(got.contains("pk_1"));
    assert!(got.contains("pk_3"));

    let q = VectorQuery::new("", vec![], 10)
        .with_filter(r#"name = "user_2""#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "pk_2");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_recall_base_scalar_semantics_match_reference() {
    let path = temp_dir("filter_only_recall_base");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("bool", DataType::Bool).not_null())
        .with_field(
            FieldSchema::new("invert_bool", DataType::Bool)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("bool_array", DataType::ArrayBool).not_null())
        .with_field(
            FieldSchema::new("invert_bool_array", DataType::ArrayBool)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("name", DataType::String).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("optional_age", DataType::Uint32))
        .with_field(
            FieldSchema::new("invert_optional_age", DataType::Uint32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("category_set", DataType::ArrayInt32))
        .with_field(
            FieldSchema::new("invert_category_set", DataType::ArrayInt32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut doc = Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_id", i as i64)
            .set("bool", i % 100 == 0)
            .set("invert_bool", i % 100 == 0)
            .set("name", format!("user_{}", i % 100))
            .set("invert_name", format!("user_{}", i % 100));

        if (i % 100) != 0 {
            doc = doc.set("optional_age", (i % 100) as u32);
            doc = doc.set("invert_optional_age", (i % 100) as u32);
        }

        let category_size = i % 100;
        if category_size > 0 {
            let category: Vec<i32> = (1..=category_size as i32).collect();
            doc = doc
                .set("category_set", Value::ArrayI32(category.clone()))
                .set("invert_category_set", Value::ArrayI32(category));
        }

        let bool_array = if i % 3 == 0 {
            vec![true, false, true]
        } else if i % 3 == 1 {
            vec![true, true, true]
        } else {
            vec![false, false, false]
        };
        doc = doc
            .set("bool_array", Value::ArrayBool(bool_array.clone()))
            .set("invert_bool_array", Value::ArrayBool(bool_array));

        doc
    }

    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..10_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // ForwardRecallTest.BoolContainAll: ids 0,3,6,...
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool_array contain_all (true, false)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 3;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // ForwardRecallTest.BoolContainAny: skip i%3==2.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool_array contain_any (true)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        if expected % 3 == 2 {
            expected += 1;
        }
    }

    // ForwardRecallTest.BoolEqTrue: 0,100,200,... (100 matches total).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool = TRuE")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // ForwardRecallTest.BoolEqFalse: start at 1, skip i%100==0.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("bool = false")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        if expected % 100 == 0 {
            expected += 1;
        }
    }

    // ForwardRecallTest.ArrayLengthEq
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("array_length(category_set) = 32")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = 32u64 + (j as u64) * 100;
        assert_eq!(doc.pk, format!("pk_{id}"));
    }

    // ForwardRecallTest.ArrayLengthGe
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("array_length(category_set) >= 32")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 32u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        while expected % 100 < 32 {
            expected += 1;
        }
    }

    // ForwardRecallTest.NotContainAny: excludes null category_set rows (i%100==0).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("category_set not contain_any (98,99,100)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        while expected % 100 >= 98 || expected % 100 == 0 {
            expected += 1;
        }
    }

    // ForwardRecallTest.StrGe (forward): skip i%100==0
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name >= 'user_1'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        if expected % 100 == 0 {
            expected += 1;
        }
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
    }

    // ForwardRecallTest.StrIn but with double quotes (reference query_info_test.cc style).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"name IN ("user_1", "user_2")"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    // InvertRecallTest.StrGe
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name >= 'user_1'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        if expected % 100 == 0 {
            expected += 1;
        }
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
    }

    // InvertRecallTest.NotContainAny: excludes null invert_category_set rows (i%100==0).
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_category_set not contain_any (98,99,100)")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        expected += 1;
        while expected % 100 >= 98 || expected % 100 == 0 {
            expected += 1;
        }
    }

    // InvertRecallTest.StrLike: escaped '_' is treated as literal underscore.
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name like 'user\_9%'"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 9u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        if expected % 100 == 9 {
            expected += 81;
        } else if expected % 100 == 99 {
            expected += 10;
        } else {
            expected += 1;
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_recall_base_dense_semantics_match_reference() {
    let path = temp_dir("vector_recall_base_dense");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(
            FieldSchema::new("dense", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let v = vec![i as f32; 4];
        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_id", i as i64)
            .set("dense", v)
    }

    // Keep this smaller than reference's 10k doc recall_base to avoid ballooning test runtime,
    // while still validating ordering + score semantics.
    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..2_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // VectorRecallTest.Basic (dense, L2 squared distance).
    let q =
        VectorQuery::new("dense", vec![0.0f32; 4], 200).with_output_fields(vec!["id".to_string()]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (i, doc) in docs.iter().enumerate() {
        let id = i as u64;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!(
            (doc.score - expected).abs() < 1e-5,
            "score mismatch for {id}: got={}, expected={}",
            doc.score,
            expected
        );
    }

    // VectorRecallTest.HybridInvertFilter: invert_id >= 1.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_filter("invert_id >= 1")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) + 1;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    // VectorRecallTest.HybridInvertFilterBfByKeys: invert_id < 199, topk=199.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 199)
        .with_filter("invert_id < 199")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 199);
    for (j, doc) in docs.iter().enumerate() {
        let id = j as u64;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    // VectorRecallTest.HybridForwardFilter: id >= 1.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_filter("id >= 1")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) + 1;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    // VectorRecallTest.HybridInvertForwardFilter: invert_id >= 1 AND id <= 100.
    let q = VectorQuery::new("dense", vec![0.0f32; 4], 200)
        .with_filter("invert_id >= 1 and id <= 100")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) + 1;
        assert_eq!(doc.pk, format!("pk_{id}"));
        let expected = (id as f32) * (id as f32) * 4.0;
        assert!((doc.score - expected).abs() < 1e-5);
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_recall_base_sparse_semantics_match_reference() {
    let path = temp_dir("vector_recall_base_sparse");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("sparse", DataType::SparseFp32)
                .with_dimension(100)
                .with_index(IndexParams::FlatSparse(FlatIndexParams::new(
                    MetricType::InnerProduct,
                ))),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let nnz = (i % 100) as usize;
        let mut indices = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        for j in 0..nnz {
            indices.push(j as u32);
            values.push(i as f32);
        }

        Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            // docs where i%100==0 set an "empty sparse vector" (treated as NULL)
            .set("sparse", Value::SparseF32 { indices, values })
    }

    // Keep this smaller than reference's 10k recall_base to avoid ballooning test runtime.
    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..2_000u64 {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    // reference forward recall expects empty sparse vectors to behave like NULL / not present.
    let fetched = col.fetch(vec!["pk_0".to_string()]).unwrap();
    let d0 = fetched.get("pk_0").expect("pk_0 exists");
    assert!(
        !d0.fields.contains_key("sparse"),
        "empty sparse vector should not round-trip as a present value"
    );

    // VectorRecallTest.Sparse: query sparse [0,1,2,3] values [1,1,1,1] with IP.
    let mut q = VectorQuery::new("sparse", Vec::new(), 200).with_output_fields(vec![]);
    q.sparse_indices = vec![0, 1, 2, 3];
    q.sparse_values = vec![1.0, 1.0, 1.0, 1.0];

    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);

    let mut expected = 1_999u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, format!("pk_{expected}"));
        let expected_score = (expected as f32) * 4.0;
        assert!((doc.score - expected_score).abs() < 1e-4);

        expected = expected.saturating_sub(1);
        while expected % 100 <= 3 {
            expected = expected.saturating_sub(1);
        }
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_dense_inner_product_score_semantics_match_reference() {
    let path = temp_dir("vector_dense_ip_score");
    let schema = CollectionSchema::new("test").with_field(
        FieldSchema::new("emb", DataType::VectorFp32)
            .with_dimension(2)
            .with_index(IndexParams::Flat(FlatIndexParams::new(
                MetricType::InnerProduct,
            ))),
    );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0]), // dot=1.0
        Doc::new("d2").set("emb", vec![0.5f32, 0.0]), // dot=0.5
        Doc::new("d3").set("emb", vec![0.1f32, 0.0]), // dot=0.1
    ])
    .unwrap();
    col.flush().unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0], 3).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].pk, "d1");
    assert!((docs[0].score - 1.0).abs() < 1e-6);
    assert_eq!(docs[1].pk, "d2");
    assert!((docs[1].score - 0.5).abs() < 1e-6);
    assert_eq!(docs[2].pk, "d3");
    assert!((docs[2].score - 0.1).abs() < 1e-6);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_dense_mips_l2_distance_semantics_match_reference() {
    fn run_case(case_name: &str, quantize: QuantizeType) {
        let path = temp_dir(&format!("vector_dense_mips_l2_{case_name}"));
        let schema = CollectionSchema::new("test").with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(2)
                .with_index(IndexParams::Flat(
                    FlatIndexParams::new(MetricType::MipsL2).with_quantize(quantize),
                )),
        );

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
        col.insert(vec![
            Doc::new("d0").set("emb", vec![2.0f32, 4.0]),
            Doc::new("d1").set("emb", vec![3.0f32, 4.0]),
            Doc::new("d2").set("emb", vec![1.0f32, 0.0]),
        ])
        .unwrap();
        col.flush().unwrap();

        let qv = vec![1.0f32, 2.0];
        let q = VectorQuery::new("emb", qv.clone(), 3).with_output_fields(vec![]);
        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 3);

        fn expected(v: &[f32], q: &[f32]) -> f32 {
            let mut ip = 0.0f32;
            let mut u2 = 0.0f32;
            let mut v2 = 0.0f32;
            for (x, y) in v.iter().zip(q.iter()) {
                ip += x * y;
                u2 += x * x;
                v2 += y * y;
            }
            let denom = u2.max(v2);
            2.0 - 2.0 * ip / denom
        }

        let d0 = expected(&[2.0, 4.0], &qv);
        let d1 = expected(&[3.0, 4.0], &qv);
        let d2 = expected(&[1.0, 0.0], &qv);

        assert_eq!(docs[0].pk, "d0");
        assert!(
            (docs[0].score - d0).abs() < 1e-4,
            "got={} expected={}",
            docs[0].score,
            d0
        );
        assert_eq!(docs[1].pk, "d1");
        assert!(
            (docs[1].score - d1).abs() < 1e-4,
            "got={} expected={}",
            docs[1].score,
            d1
        );
        assert_eq!(docs[2].pk, "d2");
        assert!(
            (docs[2].score - d2).abs() < 1e-4,
            "got={} expected={}",
            docs[2].score,
            d2
        );

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    run_case("f32", QuantizeType::Undefined);
    run_case("fp16", QuantizeType::Fp16);
}

#[test]
fn test_vector_column_indexer_style_scores_and_include_vector_across_indexes_like_reference() {
    // Port of reference's `vector_column_indexer_test.cc` at the observable boundary:
    // - inner-product scores returned as similarity (dot, larger is better),
    // - duplicate PK upsert replaces prior vector (tombstone semantics),
    // - `include_vector` round-trips the stored vector values.
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("emb", vec![1.0f32, 2.0, 3.0, 0.0]),
            Doc::new("d2").set("emb", vec![1.0f32, 2000.0, 3.0, 0.0]),
        ])
        .unwrap();

        let d2_old_id = col
            .fetch(vec!["d2".to_string()])
            .unwrap()
            .get("d2")
            .unwrap()
            .doc_id;

        // reference's column indexer overwrites by doc_id; Finch overwrites by PK via upsert, producing
        // a new doc_id and tombstoning the previous version.
        col.upsert(vec![Doc::new("d2").set("emb", vec![1.0f32, 0.0, 3.0, 0.0])])
            .unwrap();

        let fetched = col.fetch(vec!["d1".to_string(), "d2".to_string()]).unwrap();
        let d1_id = fetched.get("d1").unwrap().doc_id;
        let d2_id = fetched.get("d2").unwrap().doc_id;
        assert_ne!(d2_old_id, d2_id, "upsert must allocate a new doc_id");

        col.create_index(
            "emb",
            index_params.clone(),
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let wants_refiner = index_params
            .quantize()
            .is_some_and(|q| q != QuantizeType::Undefined);

        let mut qp = QueryParams::default();
        qp.use_refiner = wants_refiner;

        let mut q = VectorQuery::new("emb", vec![1.0, 2.0, 3.0, 0.0], 10).with_params(qp);
        q.include_vector = true;
        q.include_doc_id = true;
        q.output_fields = None;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);

        assert_eq!(docs[0].pk, "d1");
        assert!(
            (docs[0].score - 14.0).abs() < 1e-4,
            "score={}",
            docs[0].score
        );
        assert_eq!(docs[0].doc_id, d1_id);
        match docs[0].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 2.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        assert_eq!(docs[1].pk, "d2");
        assert!(
            (docs[1].score - 10.0).abs() < 1e-4,
            "score={}",
            docs[1].score
        );
        assert_eq!(docs[1].doc_id, d2_id);
        assert_ne!(docs[0].doc_id, docs[1].doc_id);
        match docs[1].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 0.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    let quantizes = [
        QuantizeType::Undefined,
        QuantizeType::Fp16,
        QuantizeType::Int8,
        QuantizeType::Int4,
    ];

    for q in quantizes {
        run_case(
            &format!("flat_{q:?}"),
            IndexParams::Flat(FlatIndexParams::new(metric).with_quantize(q)),
        );
        run_case(
            &format!("hnsw_{q:?}"),
            IndexParams::Hnsw(
                HnswIndexParams::new(metric)
                    .with_m(10)
                    .with_ef_construction(100)
                    .with_quantize(q),
            ),
        );
        run_case(
            &format!("ivf_{q:?}"),
            IndexParams::Ivf(IvfIndexParams::new(metric).with_n_list(2).with_quantize(q)),
        );
    }
}

#[test]
fn test_vector_column_indexer_style_fp16_include_vector_like_reference() {
    // Mirrors reference's `DenseDataTypeFP16` behavior (fp16 storage + fetch/search).
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_fp16_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorFp16).with_dimension(4));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        // Insert fp32 payloads into an fp16 field (reference python-style behavior: cast to fp16).
        col.insert(vec![
            Doc::new("d1").set("emb", vec![1.0f32, 2.0, 3.0, 0.0]),
            Doc::new("d2").set("emb", vec![1.0f32, 2000.0, 3.0, 0.0]),
        ])
        .unwrap();

        col.upsert(vec![Doc::new("d2").set("emb", vec![1.0f32, 0.0, 3.0, 0.0])])
            .unwrap();

        col.create_index(
            "emb",
            index_params,
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let mut q = VectorQuery::new("emb", vec![1.0, 2.0, 3.0, 0.0], 10);
        q.include_vector = true;
        q.include_doc_id = true;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].pk, "d1");
        assert_eq!(docs[1].pk, "d2");
        assert!(
            (docs[0].score - 14.0).abs() < 1e-4,
            "score={}",
            docs[0].score
        );
        assert!(
            (docs[1].score - 10.0).abs() < 1e-4,
            "score={}",
            docs[1].score
        );

        match docs[0].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 2.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }
        match docs[1].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 0.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    run_case("flat", IndexParams::Flat(FlatIndexParams::new(metric)));
    run_case(
        "hnsw",
        IndexParams::Hnsw(
            HnswIndexParams::new(metric)
                .with_m(10)
                .with_ef_construction(100),
        ),
    );
    run_case(
        "ivf",
        IndexParams::Ivf(IvfIndexParams::new(metric).with_n_list(2)),
    );
}

#[test]
fn test_vector_column_indexer_style_int8_include_vector_like_reference() {
    // Mirrors reference's `DenseDataTypeINT8` behavior at Finch's API boundary.
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_int8_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("emb", DataType::VectorInt8).with_dimension(4));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        col.insert(vec![
            Doc::new("d1").set("emb", vec![1i8, 2, 3, 0]),
            Doc::new("d2").set("emb", vec![1i8, 100, 3, 0]),
        ])
        .unwrap();

        col.upsert(vec![Doc::new("d2").set("emb", vec![1i8, 0, 3, 0])])
            .unwrap();

        col.create_index(
            "emb",
            index_params,
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let mut q = VectorQuery::new("emb", vec![1.0, 2.0, 3.0, 0.0], 10);
        q.include_vector = true;
        q.include_doc_id = true;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].pk, "d1");
        assert_eq!(docs[1].pk, "d2");
        assert!(
            (docs[0].score - 14.0).abs() < 1e-4,
            "score={}",
            docs[0].score
        );
        assert!(
            (docs[1].score - 10.0).abs() < 1e-4,
            "score={}",
            docs[1].score
        );

        match docs[0].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 2.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }
        match docs[1].fields.get("emb") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, 0.0, 3.0, 0.0]),
            other => panic!("expected emb VecF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    run_case("flat", IndexParams::Flat(FlatIndexParams::new(metric)));
    run_case(
        "hnsw",
        IndexParams::Hnsw(
            HnswIndexParams::new(metric)
                .with_m(10)
                .with_ef_construction(100),
        ),
    );
}

#[test]
fn test_sparse_vector_column_indexer_style_include_vector_like_reference() {
    fn run_case(case_name: &str, index_params: IndexParams) {
        let path = temp_dir(&format!("vector_column_indexer_sparse_{case_name}"));
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("s", DataType::SparseFp32).with_dimension(8));

        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        let q_idx = vec![0u32, 1u32, 2u32];
        let q_vals = vec![1.0f32, 2.0, 3.0];

        col.insert(vec![
            Doc::new("d1").set(
                "s",
                Value::SparseF32 {
                    indices: q_idx.clone(),
                    values: q_vals.clone(),
                },
            ),
            Doc::new("d2").set(
                "s",
                Value::SparseF32 {
                    indices: vec![0u32, 2u32],
                    values: vec![1.0f32, 3.0],
                },
            ),
        ])
        .unwrap();

        col.create_index(
            "s",
            index_params,
            CreateIndexOptions {
                rebuild: true,
                concurrency: None,
            },
        )
        .unwrap();
        col.flush().unwrap();

        let mut q = VectorQuery::new("s", Vec::new(), 10);
        q.sparse_indices = q_idx.clone();
        q.sparse_values = q_vals.clone();
        q.include_vector = true;
        q.include_doc_id = true;

        let docs = col.query(q).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].pk, "d1");
        assert_eq!(docs[1].pk, "d2");
        assert!(
            (docs[0].score - 14.0).abs() < 1e-4,
            "score={}",
            docs[0].score
        );
        assert!(
            (docs[1].score - 10.0).abs() < 1e-4,
            "score={}",
            docs[1].score
        );

        match docs[0].fields.get("s") {
            Some(Value::SparseF32 { indices, values }) => {
                assert_eq!(indices, &q_idx);
                assert_eq!(values, &q_vals);
            }
            other => panic!("expected s SparseF32, got {other:?}"),
        }

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    let metric = MetricType::InnerProduct;
    run_case(
        "flat_sparse",
        IndexParams::FlatSparse(FlatIndexParams::new(metric)),
    );
    run_case(
        "hnsw_sparse",
        IndexParams::HnswSparse(
            HnswIndexParams::new(metric)
                .with_m(10)
                .with_ef_construction(100),
        ),
    );
}

#[test]
fn test_int8_query_vector_f32_inputs_are_cast_to_int8_like_reference() {
    let path = temp_dir("int8_query_cast");
    let schema = CollectionSchema::new("test").with_field(
        FieldSchema::new("emb", DataType::VectorInt8)
            .with_dimension(4)
            .with_index(IndexParams::Flat(FlatIndexParams::new(
                MetricType::InnerProduct,
            ))),
    );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1i8, 2, 3, 0]),
        Doc::new("d2").set("emb", vec![1i8, 0, 3, 0]),
    ])
    .unwrap();
    col.flush().unwrap();

    let mut q = VectorQuery::new("emb", vec![1.9f32, 2.1, 3.0, 0.0], 2);
    q.include_doc_id = true;

    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].pk, "d1");
    // If query floats were not cast to int8, the dot would be 15.1; reference-style
    // int8 query semantics require truncation to (1,2,3,0) => dot 14.0.
    assert!(
        (docs[0].score - 14.0).abs() < 1e-4,
        "score={}",
        docs[0].score
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vector_query_dense_cosine_distance_semantics_match_reference() {
    let path = temp_dir("vector_dense_cosine_score");
    let schema = CollectionSchema::new("test").with_field(
        FieldSchema::new("emb", DataType::VectorFp32)
            .with_dimension(2)
            .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::Cosine))),
    );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        Doc::new("d1").set("emb", vec![1.0f32, 0.0]), // cosine dist = 0
        Doc::new("d2").set("emb", vec![0.0f32, 1.0]), // cosine dist = 1
        Doc::new("d3").set("emb", vec![-1.0f32, 0.0]), // cosine dist = 2
    ])
    .unwrap();
    col.flush().unwrap();

    let q = VectorQuery::new("emb", vec![1.0, 0.0], 3).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 3);

    assert_eq!(docs[0].pk, "d1");
    assert!((docs[0].score - 0.0).abs() < 1e-6);
    assert_eq!(docs[1].pk, "d2");
    assert!((docs[1].score - 1.0).abs() < 1e-6);
    assert_eq!(docs[2].pk, "d3");
    assert!((docs[2].score - 2.0).abs() < 1e-6);

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_filter_only_query_forward_and_invert_recall_semantics_match_reference() {
    let path = temp_dir("filter_only_forward_invert_recall");

    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("dummy_vec", DataType::VectorFp32).with_dimension(1))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("invert_id", DataType::Int64)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("age", DataType::Int32).not_null())
        .with_field(
            FieldSchema::new("invert_age", DataType::Int32)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("name", DataType::String).not_null())
        .with_field(
            FieldSchema::new("invert_name", DataType::String)
                .not_null()
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        )
        .with_field(FieldSchema::new("optional_age", DataType::Uint32))
        .with_field(
            FieldSchema::new("invert_optional_age", DataType::Uint32)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    fn make_doc(i: u64) -> Doc {
        let mut doc = Doc::new(format!("pk_{i}"))
            .set("id", i as i64)
            .set("invert_id", i as i64)
            .set("age", (i % 100) as i32)
            .set("invert_age", (i % 100) as i32)
            .set("name", format!("user_{}", i % 100))
            .set("invert_name", format!("user_{}", i % 100));

        if (i % 100) != 0 {
            doc = doc.set("optional_age", (i % 100) as u32);
            doc = doc.set("invert_optional_age", (i % 100) as u32);
        }

        doc
    }

    // Smaller than reference's 10k, but exercises all modulo-100 patterns + >1000 cutoffs.
    const N: u64 = 2_000;
    let mut batch: Vec<Doc> = Vec::new();
    for i in 0..N {
        batch.push(make_doc(i));
        if batch.len() == 1024 {
            col.insert(std::mem::take(&mut batch)).unwrap();
        }
    }
    if !batch.is_empty() {
        col.insert(batch).unwrap();
    }
    col.flush().unwrap();

    fn pk(i: u64) -> String {
        format!("pk_{i}")
    }

    // ── Forward numeric recall suite (reference forward_recall_test.cc patterns) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("age = 1")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1u64 + (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id > 1000")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1001u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id >= 1000")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1000u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id < 100")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 100);
    for (j, doc) in docs.iter().enumerate() {
        let id = j as u64;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id <= 100")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 101);
    for (j, doc) in docs.iter().enumerate() {
        let id = j as u64;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id <= 100 and id > 50")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for (j, doc) in docs.iter().enumerate() {
        let id = 51u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("id < 100 or id > 200")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = if j < 100 { j as u64 } else { (j as u64) + 101 };
        assert_eq!(doc.pk, pk(id));
    }

    // ── Forward string recall suite ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name = 'user_1'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1u64 + (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 40);
    let mut expected = 1u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 1 {
            expected += 1;
        } else if expected % 100 == 2 {
            expected += 99;
        } else {
            panic!("unexpected expected id state: {expected}");
        }
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    // reference forward_recall_test.cc: name like 'user_9%'
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("name like 'user_9%'")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 9u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 9 {
            expected += 81;
        } else if expected % 100 == 99 {
            expected += 10;
        } else {
            expected += 1;
        }
    }

    // ── NULL semantics (forward) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("optional_age is null")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    // ── Invert numeric recall suite (invert_* fields) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_id > 1000")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    for (j, doc) in docs.iter().enumerate() {
        let id = 1001u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_id <= 100 and invert_id > 50")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 50);
    for (j, doc) in docs.iter().enumerate() {
        let id = 51u64 + (j as u64);
        assert_eq!(doc.pk, pk(id));
    }

    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_name NOT IN ('user_1', 'user_2')")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 0u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 0 {
            expected += 3;
        } else {
            expected += 1;
        }
    }

    // reference invert_recall_test.cc: invert_name like 'user\\_9%'
    let q = VectorQuery::new("", vec![], 200)
        .with_filter(r#"invert_name like 'user\_9%'"#)
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 200);
    let mut expected = 9u64;
    for doc in docs.iter() {
        assert_eq!(doc.pk, pk(expected));
        if expected % 100 == 9 {
            expected += 81;
        } else if expected % 100 == 99 {
            expected += 10;
        } else {
            expected += 1;
        }
    }

    // ── NULL semantics (invert) ──
    let q = VectorQuery::new("", vec![], 200)
        .with_filter("invert_optional_age is null")
        .with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 20);
    for (j, doc) in docs.iter().enumerate() {
        let id = (j as u64) * 100;
        assert_eq!(doc.pk, pk(id));
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_removes_deleted_docs_and_old_segments() {
    let path = temp_dir("optimize_deletes_cleanup");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024; // force multiple flush/rotate during insert
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    let mut docs = Vec::new();
    for i in 0..200u64 {
        docs.push(
            Doc::new(format!("d{i}"))
                .set("id", i as i64)
                .set("emb", vec![i as f32; 4]),
        );
        if docs.len() == 128 {
            col.insert(std::mem::take(&mut docs)).unwrap();
        }
    }
    if !docs.is_empty() {
        col.insert(docs).unwrap();
    }

    // Ensure we actually created more than one persisted segment directory.
    col.flush().unwrap();
    let seg_dirs_before: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter(|e| e.file_name().to_string_lossy().starts_with("seg_"))
        .collect();
    assert!(
        seg_dirs_before.len() >= 2,
        "expected multiple persisted segments before optimize"
    );

    // Delete a prefix of docs.
    let to_delete: Vec<String> = (0..10u64).map(|i| format!("d{i}")).collect();
    let statuses = col.delete(to_delete).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    // Optimize into a single segment and verify tombstones are applied.
    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    let seg_dirs_after: Vec<_> = std::fs::read_dir(&path)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter(|e| e.file_name().to_string_lossy().starts_with("seg_"))
        .collect();
    assert_eq!(
        seg_dirs_after.len(),
        1,
        "optimize should remove old segment directories"
    );

    let stats = col.stats().unwrap();
    assert_eq!(
        stats.doc_count, 190,
        "deleted docs should not count as live after optimize"
    );

    // Query should skip deleted docs (d0..d9) and return d10.. first.
    let q = VectorQuery::new("emb", vec![0.0f32; 4], 5).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 5);
    assert_eq!(docs[0].pk, "d10");
    assert_eq!(docs[1].pk, "d11");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_resets_delete_bitmap_and_stats_for_middle_deletes() {
    let path = temp_dir("optimize_delete_reset_middle");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024; // force multiple persisted segments
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    let mut docs = Vec::new();
    for i in 0..200u64 {
        docs.push(
            Doc::new(format!("d{i}"))
                .set("id", i as i64)
                .set("emb", vec![i as f32; 4]),
        );
        if docs.len() == 128 {
            col.insert(std::mem::take(&mut docs)).unwrap();
        }
    }
    if !docs.is_empty() {
        col.insert(docs).unwrap();
    }

    col.flush().unwrap();

    fn current_delete_suffix(dir: &std::path::Path) -> u32 {
        let mut suffixes: Vec<u32> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let n = name.strip_prefix("delete_")?.strip_suffix(".bitmap")?;
                n.parse::<u32>().ok()
            })
            .collect();
        suffixes.sort_unstable();
        assert!(
            !suffixes.is_empty(),
            "expected at least one delete_*.bitmap in collection dir"
        );
        *suffixes.last().unwrap()
    }

    let suffix_before_delete = current_delete_suffix(&path);

    // Delete a doc in the middle of the doc_id range (not prefix/suffix).
    let statuses = col.delete(vec!["d50".to_string()]).unwrap();
    assert_eq!(statuses.len(), 1);
    assert!(statuses[0].is_ok());
    let suffix_after_delete = current_delete_suffix(&path);
    assert_eq!(
        suffix_after_delete,
        suffix_before_delete + 1,
        "delete() should rotate the delete bitmap suffix"
    );
    assert!(
        !path
            .join(format!("delete_{}.bitmap", suffix_before_delete))
            .exists(),
        "expected previous delete bitmap to be removed after delete() rotation"
    );

    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    let suffix_after_optimize = current_delete_suffix(&path);
    assert_eq!(
        suffix_after_optimize, suffix_after_delete,
        "reference parity: optimize() should not rotate/reset delete tombstones"
    );
    assert!(
        path.join(format!("delete_{}.bitmap", suffix_after_optimize))
            .exists(),
        "expected current delete bitmap to exist after optimize()"
    );

    let stats = col.stats().unwrap();
    assert_eq!(
        stats.doc_count, 199,
        "stats should not undercount after optimize()"
    );

    // Query near the deleted point should not return d50.
    let q = VectorQuery::new("emb", vec![50.0f32; 4], 5).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert!(docs.iter().all(|d| d.pk != "d50"));
    assert!(
        docs.iter().any(|d| d.pk == "d49") || docs.iter().any(|d| d.pk == "d51"),
        "expected nearest neighbors around the deleted point"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_rebuild_drops_deleted_docs_when_delete_ratio_is_high() {
    use finch_db::version::VersionManager;

    let path = temp_dir("optimize_rebuild_threshold");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("id", DataType::Int64).not_null())
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        );

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024;
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    // Insert 100 docs and flush.
    let docs: Vec<Doc> = (0..100u64)
        .map(|i| {
            Doc::new(format!("d{i}"))
                .set("id", i as i64)
                .set("emb", vec![i as f32; 4])
        })
        .collect();
    for chunk in docs.chunks(128) {
        col.insert(chunk.to_vec()).unwrap();
    }
    col.flush().unwrap();

    // Delete 50% of docs -> should cross rebuild threshold (0.3) and physically drop deleted docs.
    let to_delete: Vec<String> = (0..50u64).map(|i| format!("d{i}")).collect();
    let statuses = col.delete(to_delete).unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));

    let suffix_after_delete = VersionManager::load(&path).unwrap().current().delete_suffix;

    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    assert_eq!(
        v.delete_suffix, suffix_after_delete,
        "reference parity: optimize should not rotate/reset delete tombstones"
    );

    let stats = col.stats().unwrap();
    assert_eq!(
        stats.doc_count, 50,
        "rebuild optimize should drop deleted docs"
    );

    let persisted_count: u64 = v.persisted_segments.iter().map(|s| s.doc_count).sum();
    assert_eq!(
        persisted_count, 50,
        "persisted forward stores should only contain live docs"
    );

    // Query near the deleted region should not return d0..d49; nearest should be d50.
    let q = VectorQuery::new("emb", vec![0.0f32; 4], 1).with_output_fields(vec![]);
    let docs = col.query(q).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].pk, "d50");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_rebuild_threshold_is_strictly_greater_than_0_3_like_reference() {
    use finch_db::version::VersionManager;

    // Case 1: exactly 30% deleted -> should NOT rebuild (no physical drop).
    {
        let path = temp_dir("optimize_rebuild_threshold_boundary_no_rebuild");
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("id", DataType::Int64).not_null())
            .with_field(
                FieldSchema::new("emb", DataType::VectorFp32)
                    .with_dimension(4)
                    .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
            );
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        let docs: Vec<Doc> = (0..10u64)
            .map(|i| {
                Doc::new(format!("d{i}"))
                    .set("id", i as i64)
                    .set("emb", vec![i as f32; 4])
            })
            .collect();
        col.insert(docs).unwrap();
        col.flush().unwrap();

        let statuses = col
            .delete(vec!["d0".to_string(), "d1".to_string(), "d2".to_string()])
            .unwrap();
        assert!(statuses.iter().all(|s| s.is_ok()));

        col.optimize(OptimizeOptions::default()).unwrap();

        let vm = VersionManager::load(&path).unwrap();
        let v = vm.current();
        let persisted_count: u64 = v.persisted_segments.iter().map(|s| s.doc_count).sum();
        assert_eq!(
            persisted_count, 10,
            "at exactly 0.3 delete ratio, optimize must not rebuild and should retain tombstoned docs in forward stores"
        );
        assert_eq!(v.persisted_segments.len(), 1);
        assert_eq!(v.persisted_segments[0].segment_id, 0);

        let stats = col.stats().unwrap();
        assert_eq!(
            stats.doc_count, 7,
            "stats should still reflect live docs only"
        );

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }

    // Case 2: 40% deleted -> must rebuild (physical drop).
    {
        let path = temp_dir("optimize_rebuild_threshold_boundary_rebuild");
        let schema = CollectionSchema::new("test")
            .with_field(FieldSchema::new("id", DataType::Int64).not_null())
            .with_field(
                FieldSchema::new("emb", DataType::VectorFp32)
                    .with_dimension(4)
                    .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
            );
        let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

        let docs: Vec<Doc> = (0..10u64)
            .map(|i| {
                Doc::new(format!("d{i}"))
                    .set("id", i as i64)
                    .set("emb", vec![i as f32; 4])
            })
            .collect();
        col.insert(docs).unwrap();
        col.flush().unwrap();

        let statuses = col
            .delete(vec![
                "d0".to_string(),
                "d1".to_string(),
                "d2".to_string(),
                "d3".to_string(),
            ])
            .unwrap();
        assert!(statuses.iter().all(|s| s.is_ok()));

        col.optimize(OptimizeOptions::default()).unwrap();

        let vm = VersionManager::load(&path).unwrap();
        let v = vm.current();
        let persisted_count: u64 = v.persisted_segments.iter().map(|s| s.doc_count).sum();
        assert_eq!(
            persisted_count, 6,
            "when delete ratio is > 0.3, optimize must rebuild and physically drop deleted docs"
        );
        assert_eq!(v.persisted_segments.len(), 1);
        assert_ne!(
            v.persisted_segments[0].segment_id, 0,
            "rebuild should create a new segment id"
        );
        assert!(
            !path.join("seg_0").exists(),
            "old segment dir should be removed after rebuild"
        );

        let stats = col.stats().unwrap();
        assert_eq!(stats.doc_count, 6);

        drop(col);
        std::fs::remove_dir_all(&path).ok();
    }
}

#[test]
fn test_optimize_removes_orphan_output_segment_dir_before_writing() {
    use finch_db::version::VersionManager;

    let path = temp_dir("optimize_orphan_output_dir");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("id", DataType::Int64).not_null());

    let mut opts = CollectionOptions::default();
    opts.max_buffer_size = 1024; // force multiple persisted segments
    let col = Collection::create_and_open(&path, schema, opts).unwrap();

    let docs: Vec<Doc> = (0..200u64)
        .map(|i| {
            Doc::new(format!("d{i}"))
                .set("id", i as i64)
                .set("emb", vec![i as f32; 4])
        })
        .collect();
    for chunk in docs.chunks(128) {
        col.insert(chunk.to_vec()).unwrap();
    }
    col.flush().unwrap();

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    let active_writing = v.writing_segment_id.unwrap_or(0);
    let base_out = v.next_segment_id.max(active_writing.saturating_add(1));

    // Simulate a previous crashed optimize that left behind an orphan output directory.
    let orphan = path.join(format!("seg_{}", base_out));
    std::fs::create_dir_all(&orphan).unwrap();
    std::fs::write(orphan.join("ORPHAN"), b"stale").unwrap();
    assert!(orphan.join("ORPHAN").exists());

    col.optimize(OptimizeOptions {
        target_segment_size: Some(u64::MAX),
        ..Default::default()
    })
    .unwrap();

    // Optimize should have removed the orphan and written a valid segment directory in its place.
    assert!(path.join(format!("seg_{}", base_out)).exists());
    assert!(!path.join(format!("seg_{}/ORPHAN", base_out)).exists());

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
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set(
            "tags",
            Value::ArrayString(vec!["red".into(), "small".into()]),
        ),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set(
            "tags",
            Value::ArrayString(vec!["blue".into(), "small".into()]),
        ),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("tags", Value::ArrayString(vec!["green".into()])),
    ])
    .unwrap();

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
            FieldSchema::new("tags", DataType::ArrayString)
                .with_index(IndexParams::Invert(InvertIndexParams::default())),
        );

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![
        Doc::new("a").set("emb", vec![1.0f32, 0.0, 0.0, 0.0]).set(
            "tags",
            Value::ArrayString(vec!["red".into(), "small".into()]),
        ),
        Doc::new("b").set("emb", vec![0.9f32, 0.1, 0.0, 0.0]).set(
            "tags",
            Value::ArrayString(vec!["blue".into(), "small".into()]),
        ),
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

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set(
            "tags",
            Value::ArrayString(vec!["red".into(), "small".into()]),
        )])
    .unwrap();

    // contain list length must be <= 32.
    let mut many = Vec::new();
    for i in 0..33 {
        many.push(format!("'t{}'", i));
    }
    let filter = format!("tags contain_any ({})", many.join(", "));
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(&filter);
    assert!(col.query(q).is_err());

    // array fields only support contain_* ops.
    let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("tags = 'red'");
    assert!(col.query(q).is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_array_length_validation_error_messages_match_reference() {
    // Mirrors reference `QueryInfoTest` array_length analyzer cases:
    // - ArrayLengthNonExistField
    // - ArrayLengthOnNonArrayField
    // - ArrayLengthInvalidArgument
    // - ArrayLengthInvalidOp
    let path = temp_dir("filter_array_length_validation");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("name", DataType::String))
        .with_field(FieldSchema::new("tags", DataType::ArrayString));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("name", "alice")
        .set(
            "tags",
            Value::ArrayString(vec!["red".into(), "small".into()]),
        )])
    .unwrap();

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(not_exist_field) > 1"),
        )
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length argument not found in schema"));

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(name) > 1"),
        )
        .unwrap_err();
    assert!(err.message().contains("array_length only support array"));

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(tags) > '1'"),
        )
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    // array_length only accepts integer literals (not integer-valued floats).
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(tags) = 1.0"),
        )
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    // array_length compares are u32-like; negatives are rejected.
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(tags) = -1"),
        )
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    // array_length RHS must be an integer literal token (functions are rejected).
    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(tags) > array_length(tags)"),
        )
        .unwrap_err();
    assert!(err
        .message()
        .contains("array_length right side only support integer"));

    let err = col
        .query(
            VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10)
                .with_filter("array_length(tags) like '%'"),
        )
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_relation_expr_shape_validation_matches_reference() {
    let path = temp_dir("filter_relation_expr_shape_validation");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("rank", DataType::Int32))
        .with_field(FieldSchema::new("name", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("rank", 1i32)
        .set("name", "alice")])
        .unwrap();

    // relation expr requires identifier on LHS (no `value = field`).
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("1 = rank"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // RHS cannot be another field identifier (value_expr is CONST or FUNC).
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = name"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // arithmetic operators are not supported in the filter grammar.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = rank + 1"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // `+` is not part of numeric tokens in the filter grammar.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = +1"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // `- 1` is a syntax error (negative numbers must be a single token: `-1`).
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = - 1"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // parentheses are not allowed around values/identifiers in relation exprs.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = (1)"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("(rank) = 1"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // `-1` is accepted as an integer literal token (even if it doesn't match any rows).
    let results = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = -1"))
        .unwrap();
    assert!(results.is_empty());

    // only array_length(...) is supported as a function in relation exprs.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("abs(rank) = 1"))
        .unwrap_err();
    assert!(err.message().contains("Function is not supported. abs"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_scientific_notation_float_literals_are_supported_like_reference() {
    let path = temp_dir("filter_scientific_notation_floats");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("score", DataType::Float64));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("score", 1000.0f64)])
        .unwrap();

    for filter in ["score = 1e3", "score = 1e+3", "score = 1E3", "score = 1E+3"] {
        let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter(filter);
        let out = col.query(q).unwrap();
        assert_eq!(out.len(), 1, "filter={filter}");
        assert_eq!(out[0].pk, "a");
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_query_filter_null_literal_and_empty_in_list_are_syntax_errors_like_reference() {
    let path = temp_dir("filter_null_and_empty_in");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("rank", DataType::Int32));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![Doc::new("a")
        .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
        .set("rank", 1i32)])
        .unwrap();

    // reference grammar parity: NULL is not a valid constant in relation expressions.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank = NULL"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank IN (NULL)"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

    // reference grammar parity: `IN ()` is a syntax error.
    let err = col
        .query(VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("rank IN ()"))
        .unwrap_err();
    assert!(err.message().contains("syntax error"));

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
        Doc::new("a")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("name", "alice"),
        Doc::new("b")
            .set("emb", vec![0.9f32, 0.1, 0.0, 0.0])
            .set("name", "alix"),
        Doc::new("c")
            .set("emb", vec![0.8f32, 0.2, 0.0, 0.0])
            .set("name", "ali1"),
        Doc::new("d")
            .set("emb", vec![0.7f32, 0.3, 0.0, 0.0])
            .set("name", "bob"),
    ])
    .unwrap();

    let q_prefix =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("name LIKE 'ali%'");
    let prefix_results = col.query(q_prefix).unwrap();
    assert_eq!(prefix_results.len(), 3);

    let q_suffix =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("name LIKE '%ix'");
    let suffix_results = col.query(q_suffix).unwrap();
    assert_eq!(suffix_results.len(), 1);
    assert_eq!(suffix_results[0].pk, "b");

    let q_single_char =
        VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 10).with_filter("name LIKE 'ali_'");
    let single_char_results = col.query(q_single_char).unwrap();
    let single_char_pks: std::collections::HashSet<_> =
        single_char_results.iter().map(|d| d.pk.as_str()).collect();
    assert_eq!(single_char_pks.len(), 2);
    assert!(single_char_pks.contains("b"));
    assert!(single_char_pks.contains("c"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
