mod common;
use common::*;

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
    assert!(
        statuses.iter().all(|s| s.is_ok()),
        "all inserts should succeed"
    );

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
fn test_system_columns_work_in_filters_and_sql_queries() {
    let path = temp_dir("system_cols_sql");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    // Force two persisted segments: [0,1] then [2,3].
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();
    col.insert(vec![
        make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
        make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
    ])
    .unwrap();
    col.flush().unwrap();

    // Filter on _finch_uid_ (primary key).
    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_USER_ID} = 'd2'")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(Vec::new()),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d2");
    assert_eq!(res[0].doc_id, 2);

    // Filter on _finch_g_doc_id_.
    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_GLOBAL_DOC_ID} >= 3")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(Vec::new()),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d3");
    assert_eq!(res[0].doc_id, 3);

    // Filter on _finch_row_id_ should match row 0 in each segment => doc_id 0 and 2.
    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_LOCAL_ROW_ID} = 0")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(Vec::new()),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    let ids: Vec<u64> = res.iter().map(|d| d.doc_id).collect();
    assert_eq!(ids, vec![0, 2]);

    // SQL surface: project system columns into fields, and support vector condition.
    let res = col.query_sql(&format!(
        "SELECT {SYS_USER_ID}, {SYS_LOCAL_ROW_ID}, {SYS_GLOBAL_DOC_ID} FROM test WHERE {SYS_LOCAL_ROW_ID} = 0 LIMIT 10"
    )).unwrap();
    assert_eq!(res.len(), 2);
    for d in &res {
        assert_eq!(
            d.fields.get(SYS_USER_ID).and_then(|v| v.as_str()),
            Some(d.pk.as_str())
        );
        assert!(matches!(
            d.fields.get(SYS_LOCAL_ROW_ID),
            Some(Value::U64(0))
        ));
        assert!(matches!(d.fields.get(SYS_GLOBAL_DOC_ID), Some(Value::U64(x)) if *x == d.doc_id));
    }

    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [1,0,0,0] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");
    assert_eq!(
        res[0].fields.get(SYS_USER_ID).and_then(|v| v.as_str()),
        Some("d0")
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_row_id_semantics_match_reference_after_optimize_rebuild_compaction() {
    // reference `_finch_row_id_` is a segment-local row index (0..doc_count-1).
    // When optimize runs in "rebuild" mode (drop deletes), global doc_ids can
    // become sparse within the output segment; `_finch_row_id_` must remain
    // dense and reflect the row order within the rebuilt segment.
    let path = temp_dir("row_id_rebuild_compaction");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
            make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
            make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
            make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
            make_doc("d4", vec![1.0, 1.0, 0.0, 0.0], "d4"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Delete 2/5 docs => delete ratio 40% (> 30%), so optimize should rebuild.
    let dels = col
        .delete(vec!["d1".to_string(), "d3".to_string()])
        .unwrap();
    assert!(dels.iter().all(|s| s.is_ok()));

    col.optimize(OptimizeOptions::default()).unwrap();

    // Filter-only scan: ensure `_finch_row_id_` is dense and matches doc-id order rank.
    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: None,
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    let mut pairs: Vec<(u64, u64)> = res
        .iter()
        .map(|d| {
            let row_id = match d.fields.get(SYS_LOCAL_ROW_ID) {
                Some(Value::U64(v)) => *v,
                other => panic!("expected _finch_row_id_ to be U64, got {other:?}"),
            };
            (d.doc_id, row_id)
        })
        .collect();
    pairs.sort_by_key(|(doc_id, _)| *doc_id);
    assert_eq!(pairs, vec![(0, 0), (2, 1), (4, 2)]);

    // Filter by row_id should use the rebuilt segment-local row index.
    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_LOCAL_ROW_ID} = 1")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].doc_id, 2);
    assert!(matches!(
        res[0].fields.get(SYS_LOCAL_ROW_ID),
        Some(Value::U64(1))
    ));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_optimize_rebuild_creates_new_segment_and_removes_old_segment_dirs() {
    use finch_db::version::VersionManager;

    let path = temp_dir("optimize_rebuild_segment_ids");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let st = col
        .insert(vec![
            make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
            make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
            make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
            make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
            make_doc("d4", vec![1.0, 1.0, 0.0, 0.0], "d4"),
        ])
        .unwrap();
    assert!(st.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    assert!(
        path.join("seg_0").exists(),
        "expected persisted seg_0 after flush"
    );

    // Trigger rebuild mode by exceeding the delete ratio threshold.
    let dels = col
        .delete(vec!["d1".to_string(), "d3".to_string()])
        .unwrap();
    assert!(dels.iter().all(|s| s.is_ok()));
    col.optimize(OptimizeOptions::default()).unwrap();
    drop(col);

    // rebuild compaction writes new segment ids and removes old persisted segment dirs.
    assert!(
        !path.join("seg_0").exists(),
        "expected old seg_0 to be removed"
    );

    let vm = VersionManager::load(&path).unwrap();
    let v = vm.current();
    assert_eq!(
        v.persisted_segments.len(),
        1,
        "expected single rebuilt output segment"
    );
    let out_id = v.persisted_segments[0].segment_id;
    assert!(
        out_id >= 2,
        "expected rebuilt segment id to be >= 2, got {out_id}"
    );
    assert!(path.join(format!("seg_{out_id}")).exists());

    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_row_id_semantics_preserve_holes_when_optimize_does_not_rebuild() {
    // When delete ratio is below the rebuild threshold, optimize should not drop deleted docs.
    // `_finch_row_id_` should remain the segment-local row index and therefore preserve holes for
    // deleted rows (reference behavior).
    let path = temp_dir("row_id_no_rebuild_holes");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
            make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
            make_doc("d2", vec![0.0, 0.0, 1.0, 0.0], "d2"),
            make_doc("d3", vec![0.0, 0.0, 0.0, 1.0], "d3"),
            make_doc("d4", vec![1.0, 1.0, 0.0, 0.0], "d4"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Delete 1/5 docs => delete ratio 20% (<= 30%), so optimize should not rebuild.
    let dels = col.delete(vec!["d1".to_string()]).unwrap();
    assert!(dels.iter().all(|s| s.is_ok()));

    col.optimize(OptimizeOptions::default()).unwrap();

    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: None,
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    let mut pairs: Vec<(u64, u64)> = res
        .iter()
        .map(|d| {
            let row_id = match d.fields.get(SYS_LOCAL_ROW_ID) {
                Some(Value::U64(v)) => *v,
                other => panic!("expected _finch_row_id_ to be U64, got {other:?}"),
            };
            (d.doc_id, row_id)
        })
        .collect();
    pairs.sort_by_key(|(doc_id, _)| *doc_id);
    assert_eq!(pairs, vec![(0, 0), (2, 2), (3, 3), (4, 4)]);

    // Deleted row_id should return no docs.
    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_LOCAL_ROW_ID} = 1")),
        include_vector: false,
        include_doc_id: true,
        output_fields: Some(vec![SYS_LOCAL_ROW_ID.to_string()]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert!(res.is_empty());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_vectorquery_output_fields_support_system_columns() {
    let path = temp_dir("system_cols_output_fields");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    let q = VectorQuery {
        topk: 10,
        field_name: String::new(),
        id: None,
        query_vector: Vec::new(),
        query_vector_u32: Vec::new(),
        query_vector_u64: Vec::new(),
        sparse_indices: Vec::new(),
        sparse_values: Vec::new(),
        filter: Some(format!("{SYS_GLOBAL_DOC_ID} >= 0")),
        include_vector: false,
        include_doc_id: false, // should be upgraded internally due to system columns
        output_fields: Some(vec![
            SYS_USER_ID.to_string(),
            SYS_LOCAL_ROW_ID.to_string(),
            SYS_GLOBAL_DOC_ID.to_string(),
            SYS_SCORE.to_string(),
        ]),
        query_params: QueryParams::default(),
    };
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 2);
    for d in &res {
        assert_eq!(
            d.fields.get(SYS_USER_ID).and_then(|v| v.as_str()),
            Some(d.pk.as_str())
        );
        assert!(matches!(d.fields.get(SYS_GLOBAL_DOC_ID), Some(Value::U64(x)) if *x == d.doc_id));
        // With a single persisted segment, row_id == doc_id.
        assert!(matches!(d.fields.get(SYS_LOCAL_ROW_ID), Some(Value::U64(x)) if *x == d.doc_id));
        assert!(matches!(d.fields.get(SYS_SCORE), Some(Value::F32(x)) if *x == 0.0));
    }

    let mut q = VectorQuery::new("emb", vec![1.0f32, 0.0, 0.0, 0.0], 2);
    q.output_fields = Some(vec![SYS_SCORE.to_string()]);
    let res = col.query(q).unwrap();
    assert_eq!(res.len(), 2);
    for d in &res {
        let Some(Value::F32(s)) = d.fields.get(SYS_SCORE) else {
            panic!("expected {SYS_SCORE} in fields: {d:?}");
        };
        assert!(
            (*s - d.score).abs() <= 1e-6,
            "score mismatch: field={s} member={} doc={d:?}",
            d.score
        );
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_keyword_identifiers_and_aliases_are_handled_like_reference_dialect() {
    let path = temp_dir("sql_keyword_ident_alias");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("or", DataType::Int64))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("or", 1i64)
                .set("label", "d0"),
            Doc::new("d1")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("or", 2i64)
                .set("label", "d1"),
        ])
        .unwrap();
    assert!(
        statuses.iter().all(|s| s.is_ok()),
        "expected insert to succeed, got statuses: {statuses:?}"
    );
    col.flush().unwrap();

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").expect("d1 should exist");
    assert!(
        matches!(d1.fields.get("or"), Some(Value::I64(2))),
        "d1={d1:?}"
    );

    // Sanity-check persisted-segment filtering for keyword field names.
    let direct = col
        .query(
            VectorQuery::new("", Vec::<f32>::new(), 10)
                .with_filter("or = 2")
                .with_output_fields(vec!["or".to_string()]),
        )
        .unwrap();
    assert_eq!(direct.len(), 1);
    assert!(matches!(direct[0].fields.get("or"), Some(Value::I64(2))));

    // Keyword identifier ("or") should be usable as a field name.
    let res = col
        .query_sql("SELECT or FROM test WHERE or = 2 LIMIT 10")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert!(matches!(res[0].fields.get("or"), Some(Value::I64(2))));

    // Scalar alias should rename the output field when not selecting '*'.
    let res = col
        .query_sql("SELECT label AS l FROM test WHERE or = 1 LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].fields.get("l").and_then(|v| v.as_str()), Some("d0"));
    assert!(!res[0].fields.contains_key("label"));

    // Asterisk + alias should keep the original column and add the alias.
    let res = col
        .query_sql("SELECT *, label AS l FROM test WHERE or = 1 LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(
        res[0].fields.get("label").and_then(|v| v.as_str()),
        Some("d0")
    );
    assert_eq!(res[0].fields.get("l").and_then(|v| v.as_str()), Some("d0"));

    // Vector alias should rename the vector output field.
    let res = col
        .query_sql("SELECT emb AS e FROM test WHERE _finch_uid_ = 'd0' LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert!(!res[0].fields.contains_key("emb"));
    assert!(matches!(res[0].fields.get("e"), Some(Value::VecF32(v)) if v.len() == 4));

    // System column alias.
    let res = col
        .query_sql("SELECT _finch_uid_ AS u FROM test WHERE _finch_uid_ = 'd1' LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].fields.get("u").and_then(|v| v.as_str()), Some("d1"));
    assert!(!res[0].fields.contains_key(SYS_USER_ID));

    // Table name mismatch should be rejected.
    let err = col
        .query_sql("SELECT * FROM other WHERE or = 1 LIMIT 1")
        .unwrap_err();
    assert!(err.code == StatusCode::InvalidArgument);
    assert!(err.message.contains("table not found"), "err={err:?}");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_and_filter_accept_leading_digit_and_dash_identifiers_like_reference() {
    // REGULAR_ID allows identifiers starting with digits and containing '-'.
    // This test mirrors `reference/tests/db/sqlengine/query_info_test.cc` which uses
    // `1collection` and `1-dash_score_field` in filters.
    let path = temp_dir("sql_leading_digit_dash_ident");
    let schema = CollectionSchema::new("1collection")
        .with_field(FieldSchema::new("name", DataType::Uint32))
        .with_field(FieldSchema::new("1-dash_score_field", DataType::String))
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(2));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("name", 1u32)
                .set("1-dash_score_field", "nope")
                .set("emb", vec![0.0f32, 0.0]),
            Doc::new("d1")
                .set("name", 4u32)
                .set("1-dash_score_field", "test")
                .set("emb", vec![0.0f32, 0.0]),
            Doc::new("d2")
                .set("name", 10u32)
                .set("1-dash_score_field", "nope")
                .set("emb", vec![0.0f32, 0.0]),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // Filter parsing: ensure the dash identifier is treated as a field, not arithmetic.
    let docs = col
        .query(
            VectorQuery::new("", Vec::<f32>::new(), 10)
                .with_filter("name < 3 OR name = 4 OR 1-dash_score_field = 'test'"),
        )
        .unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].pk, "d0");
    assert_eq!(docs[1].pk, "d1");

    // SQL parsing: unquoted leading-digit/dash field name in SELECT/WHERE.
    let res = col
        .query_sql("SELECT 1-dash_score_field FROM 1collection WHERE 1-dash_score_field = \"test\" LIMIT 10")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(
        res[0]
            .fields
            .get("1-dash_score_field")
            .and_then(|v| v.as_str()),
        Some("test")
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_order_by_sorts_and_does_not_leak_hidden_fetch_fields() {
    let path = temp_dir("sql_order_by");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb", DataType::VectorFp32).with_dimension(4))
        .with_field(FieldSchema::new("n", DataType::Int64))
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("n", 2i64)
                .set("label", "b"),
            Doc::new("d1")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("n", 1i64)
                .set("label", "a"),
            // Missing `n` should sort as NULL (last).
            Doc::new("d2")
                .set("emb", vec![0.0f32, 0.0, 1.0, 0.0])
                .set("label", "c"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    let res = col
        .query_sql("SELECT label FROM test ORDER BY n ASC LIMIT 10")
        .unwrap();
    assert_eq!(
        res.iter().map(|d| d.pk.as_str()).collect::<Vec<_>>(),
        vec!["d1", "d0", "d2"]
    );
    // Hidden ORDER BY field should not appear in output when not selected.
    for d in &res {
        assert!(!d.fields.contains_key("n"), "unexpected n leaked: {d:?}");
    }

    let res = col
        .query_sql("SELECT label FROM test ORDER BY n DESC LIMIT 10")
        .unwrap();
    assert_eq!(
        res.iter().map(|d| d.pk.as_str()).collect::<Vec<_>>(),
        vec!["d0", "d1", "d2"]
    );

    let res = col
        .query_sql("SELECT _finch_uid_ FROM test ORDER BY _finch_g_doc_id_ DESC LIMIT 10")
        .unwrap();
    assert_eq!(
        res.iter().map(|d| d.pk.as_str()).collect::<Vec<_>>(),
        vec!["d2", "d1", "d0"]
    );

    // ORDER BY vector fields should be rejected.
    let err = col
        .query_sql("SELECT * FROM test ORDER BY emb ASC LIMIT 10")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_score_virtual_column_and_limit_signed_int_parity() {
    let path = temp_dir("sql_score_and_limit");
    let schema = CollectionSchema::new("test")
        .with_field(
            FieldSchema::new("emb", DataType::VectorFp32)
                .with_dimension(4)
                .with_index(IndexParams::Flat(FlatIndexParams::new(MetricType::L2))),
        )
        .with_field(FieldSchema::new("label", DataType::String));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    let statuses = col
        .insert(vec![
            Doc::new("d0")
                .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
                .set("label", "d0"),
            Doc::new("d1")
                .set("emb", vec![0.0f32, 1.0, 0.0, 0.0])
                .set("label", "d1"),
            Doc::new("d2")
                .set("emb", vec![10.0f32, 0.0, 0.0, 0.0])
                .set("label", "d2"),
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()));
    col.flush().unwrap();

    // LIMIT accepts signed integers; <=0 behaves like "unset" and uses the default topN.
    let res = col.query_sql("SELECT label FROM test LIMIT 0").unwrap();
    assert_eq!(res.len(), 3);
    let res = col.query_sql("SELECT label FROM test LIMIT -1").unwrap();
    assert_eq!(res.len(), 3);

    // `_finch_score` is a virtual output column (backed by Doc.score).
    let res = col
        .query_sql("SELECT _finch_uid_, _finch_score AS s FROM test WHERE emb = [1,0,0,0] ORDER BY _finch_score ASC LIMIT 3")
        .unwrap();
    assert_eq!(res.len(), 3);
    assert_eq!(res[0].pk, "d0"); // exact match should rank first
    let scores: Vec<f32> = res
        .iter()
        .map(|d| match d.fields.get("s") {
            Some(Value::F32(x)) => *x,
            other => panic!("expected s to be F32, got {other:?}"),
        })
        .collect();
    assert!(
        scores[0] <= scores[1] && scores[1] <= scores[2],
        "scores={scores:?}"
    );

    let res = col
        .query_sql(
            "SELECT _finch_uid_ FROM test WHERE emb = [1,0,0,0] ORDER BY _finch_score DESC LIMIT 3",
        )
        .unwrap();
    assert_eq!(res.len(), 3);
    assert_eq!(res[0].pk, "d2"); // farthest should rank first with DESC

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_matrix_vector_literal_is_flattened_into_a_single_query_vector() {
    let path = temp_dir("sql_matrix_vec_flatten");
    let schema = basic_schema(8);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    // Single-row matrix is accepted (equivalent to a plain vector literal).
    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [[1,0,0,0,0,1,0,0]] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");

    // Multi-row matrix literals are flattened by concatenation.
    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [[1,0,0,0],[0,1,0,0]] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_vector_condition_validation_and_vector_literal_lexing_match_reference() {
    let path = temp_dir("sql_vec_validation");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    // Vector fields only support '=' in the SQL WHERE clause.
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb != [1,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("vector field only support EQ"),
        "err={err:?}"
    );

    // Vector fields must compare against a VECTOR/MATRIX literal (not a scalar).
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = 1 LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("invalid vector value node"),
        "err={err:?}"
    );

    // Non-vector fields cannot be compared to vector literals.
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE label = [1,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message.contains("field type and value type not match"),
        "err={err:?}"
    );

    // Schema-free fields cannot be compared against vectors (reference semantic error).
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE unknown = [1,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(
        err.message
            .contains("vector vector not supported for schema free field"),
        "err={err:?}"
    );

    // reference VECTOR token does not allow `1.` (digits required after '.').
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [1.,0,0,0] LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("vector format error"), "err={err:?}");

    // reference VECTOR token allows leading-dot floats like `.1`.
    let res = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE emb = [.1,0,0,0] LIMIT 1")
        .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pk, "d0");

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_sql_function_call_is_not_allowed_in_like_in_is_null_or_contain_positions_like_reference_grammar(
) {
    let path = temp_dir("sql_func_left_restrictions");
    let schema = basic_schema(4);

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();
    col.insert(vec![
        make_doc("d0", vec![1.0, 0.0, 0.0, 0.0], "d0"),
        make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "d1"),
    ])
    .unwrap();
    col.flush().unwrap();

    // reference grammar only allows function_call rel_oper value_expr.
    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) IS NULL LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) LIKE 'a%' LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    let err = col
        .query_sql("SELECT _finch_uid_ FROM test WHERE array_length(label) IN (1, 2) LIMIT 1")
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

    let err = col
        .query_sql(
            "SELECT _finch_uid_ FROM test WHERE array_length(label) CONTAIN_ANY ('a') LIMIT 1",
        )
        .unwrap_err();
    assert_eq!(err.code, StatusCode::InvalidArgument, "err={err:?}");
    assert!(err.message.contains("syntax error"), "err={err:?}");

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
            .set(
                "emb16",
                vec![
                    f16::from_f32(1.0),
                    f16::from_f32(0.0),
                    f16::from_f32(0.0),
                    f16::from_f32(0.0),
                ],
            )
            .set("emb8", vec![1i8, 0, 0, 0]),
        Doc::new("b")
            .set(
                "emb16",
                vec![
                    f16::from_f32(0.0),
                    f16::from_f32(1.0),
                    f16::from_f32(0.0),
                    f16::from_f32(0.0),
                ],
            )
            .set("emb8", vec![0i8, 1, 0, 0]),
    ])
    .unwrap();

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
fn test_fp16_fields_round_f32_payloads_on_write_like_reference() {
    let path = temp_dir("fp16_rounding_on_write");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb16", DataType::VectorFp16).with_dimension(4))
        .with_field(FieldSchema::new("sparse16", DataType::SparseFp16).with_dimension(8));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let emb_in = vec![0.1f32, 0.2, 0.3, 0.4];
    let emb_expected: Vec<f32> = emb_in.iter().map(|&x| f16::from_f32(x).to_f32()).collect();

    let sparse_indices = vec![1u32, 3u32, 7u32];
    let sparse_values_in = vec![0.3333f32, 0.12345, -0.9876];
    let sparse_values_expected: Vec<f32> = sparse_values_in
        .iter()
        .map(|&x| f16::from_f32(x).to_f32())
        .collect();

    col.insert(vec![Doc::new("d1").set("emb16", emb_in.clone()).set(
        "sparse16",
        Value::SparseF32 {
            indices: sparse_indices.clone(),
            values: sparse_values_in.clone(),
        },
    )])
    .unwrap();

    // Validate in-memory write normalization via fetch().
    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").unwrap();
    match d1.fields.get("emb16") {
        Some(Value::VecF32(v)) => assert_eq!(v, &emb_expected),
        other => panic!("expected emb16 VecF32, got {other:?}"),
    }
    match d1.fields.get("sparse16") {
        Some(Value::SparseF32 { indices, values }) => {
            assert_eq!(indices, &sparse_indices);
            assert_eq!(values, &sparse_values_expected);
        }
        other => panic!("expected sparse16 SparseF32, got {other:?}"),
    }

    // Validate persisted round-trip.
    col.flush().unwrap();
    drop(col);

    let reopened = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = reopened.fetch(vec!["d1".to_string()]).unwrap();
    let d1 = fetched.get("d1").unwrap();
    match d1.fields.get("emb16") {
        Some(Value::VecF32(v)) => assert_eq!(v, &emb_expected),
        other => panic!("expected emb16 VecF32, got {other:?}"),
    }
    match d1.fields.get("sparse16") {
        Some(Value::SparseF32 { indices, values }) => {
            assert_eq!(indices, &sparse_indices);
            assert_eq!(values, &sparse_values_expected);
        }
        other => panic!("expected sparse16 SparseF32, got {other:?}"),
    }

    drop(reopened);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_integer_vector_fields_normalize_f32_payloads_on_write() {
    let path = temp_dir("int_vec_normalize_on_write");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("i8v", DataType::VectorInt8).with_dimension(4));

    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    let statuses = col
        .insert(vec![
            Doc::new("d1").set("i8v", vec![1.9f32, -1.9, 9999.0, f32::NAN])
        ])
        .unwrap();
    assert!(statuses.iter().all(|s| s.is_ok()), "statuses={statuses:?}");

    fn assert_doc(doc: &Doc) {
        match doc.fields.get("i8v") {
            Some(Value::VecF32(v)) => assert_eq!(v, &vec![1.0, -1.0, i8::MAX as f32, 0.0]),
            other => panic!("expected i8v VecF32, got {other:?}"),
        }
    }

    let fetched = col.fetch(vec!["d1".to_string()]).unwrap();
    assert_doc(fetched.get("d1").unwrap());

    col.flush().unwrap();
    drop(col);

    let reopened = Collection::open(&path, CollectionOptions::default()).unwrap();
    let fetched = reopened.fetch(vec!["d1".to_string()]).unwrap();
    assert_doc(fetched.get("d1").unwrap());

    drop(reopened);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_schema_rejects_unsupported_dense_vector_dtypes_like_reference() {
    let path = temp_dir("insert_vec_fp64_int16_int4");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("emb64", DataType::VectorFp64).with_dimension(4))
        .with_field(FieldSchema::new("emb16", DataType::VectorInt16).with_dimension(4))
        .with_field(FieldSchema::new("emb4", DataType::VectorInt4).with_dimension(4));

    let err = match Collection::create_and_open(&path, schema, CollectionOptions::default()) {
        Ok(_) => panic!("expected schema validation error"),
        Err(err) => err,
    };
    assert!(
        err.message.contains("dense_vector's data type"),
        "err={err}"
    );
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_schema_rejects_binary_dense_vectors_like_reference() {
    let path = temp_dir("insert_vec_binary");
    let schema = CollectionSchema::new("test")
        .with_field(FieldSchema::new("b32", DataType::VectorBinary32).with_dimension(2))
        .with_field(FieldSchema::new("b64", DataType::VectorBinary64).with_dimension(1));

    let err = match Collection::create_and_open(&path, schema, CollectionOptions::default()) {
        Ok(_) => panic!("expected schema validation error"),
        Err(err) => err,
    };
    assert!(
        err.message.contains("dense_vector's data type"),
        "err={err}"
    );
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
    let q = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 10).with_filter("age = 30");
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
    let statuses = col
        .insert(vec![Doc::new("bad/pk")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("label", "x")])
        .unwrap();
    assert!(statuses[0].is_err());

    // Missing required (not-null) field
    let statuses = col
        .insert(vec![Doc::new("ok").set("emb", vec![1.0f32, 0.0, 0.0, 0.0])])
        .unwrap();
    assert!(statuses[0].is_err());

    // Unknown field
    let statuses = col
        .insert(vec![Doc::new("ok2")
            .set("emb", vec![1.0f32, 0.0, 0.0, 0.0])
            .set("label", "x")
            .set("unknown", 1i64)])
        .unwrap();
    assert!(statuses[0].is_err());

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_insert_duplicate_pk() {
    let path = temp_dir("dup_pk");
    let schema = basic_schema(4);
    let col = Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap();

    col.insert(vec![make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a")])
        .unwrap();
    let results = col
        .insert(vec![make_doc("d1", vec![0.0, 1.0, 0.0, 0.0], "b")])
        .unwrap();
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
    ])
    .unwrap();

    // Default behavior: all scalar fields returned, vectors/doc_id excluded.
    let q_default = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1);
    let default_results = col.query(q_default).unwrap();
    assert_eq!(default_results.len(), 1);
    let default_doc = &default_results[0];
    assert_eq!(default_doc.doc_id, 0);
    assert!(default_doc.fields.contains_key("label"));
    assert!(default_doc.fields.contains_key("category"));
    assert!(!default_doc.fields.contains_key("emb"));

    // output_fields may include "*" (asterisk) to mean "all scalar fields".
    let q_star = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["*".to_string()]);
    let star_results = col.query(q_star).unwrap();
    assert_eq!(star_results.len(), 1);
    let star_doc = &star_results[0];
    assert!(star_doc.fields.contains_key("label"));
    assert!(star_doc.fields.contains_key("category"));
    assert!(!star_doc.fields.contains_key("emb"));

    // Mixed "*" and explicit fields still acts like "*".
    let q_star_mixed = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string(), "*".to_string()]);
    let star_mixed_results = col.query(q_star_mixed).unwrap();
    assert_eq!(star_mixed_results.len(), 1);
    let star_mixed_doc = &star_mixed_results[0];
    assert!(star_mixed_doc.fields.contains_key("label"));
    assert!(star_mixed_doc.fields.contains_key("category"));
    assert!(!star_mixed_doc.fields.contains_key("emb"));

    // Explicit include flags should expose vector and internal doc_id.
    let mut q_with_includes = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1);
    q_with_includes.include_vector = true;
    q_with_includes.include_doc_id = true;
    let include_results = col.query(q_with_includes).unwrap();
    assert_eq!(include_results.len(), 1);
    let include_doc = &include_results[0];
    assert_eq!(include_doc.pk, "d2");
    let fetched = col.fetch(vec!["d2".to_string()]).unwrap();
    assert_eq!(include_doc.doc_id, fetched.get("d2").unwrap().doc_id);
    assert!(include_doc.fields.contains_key("emb"));

    // Compatibility tri-state semantics:
    // Some([]) => return no fields.
    let q_no_fields =
        VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1).with_output_fields(vec![]);
    let no_field_results = col.query(q_no_fields).unwrap();
    assert_eq!(no_field_results.len(), 1);
    assert!(no_field_results[0].fields.is_empty());

    // include_vector is independent of output_fields. When
    // output_fields=[] (select nothing) and include_vector=true, reference still
    // returns vector fields.
    let mut q_vec_only =
        VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1).with_output_fields(vec![]);
    q_vec_only.include_vector = true;
    let vec_only_results = col.query(q_vec_only).unwrap();
    assert_eq!(vec_only_results.len(), 1);
    assert!(vec_only_results[0].fields.contains_key("emb"));
    assert!(!vec_only_results[0].fields.contains_key("label"));
    assert!(!vec_only_results[0].fields.contains_key("category"));

    // Some([...]) => return selected fields only.
    let q_selected = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string()]);
    let selected_results = col.query(q_selected).unwrap();
    assert_eq!(selected_results.len(), 1);
    let selected_doc = &selected_results[0];
    assert_eq!(selected_doc.fields.len(), 1);
    assert!(selected_doc.fields.contains_key("label"));

    // Filter-only query: "*" should behave like default-all.
    let q_filter_star = VectorQuery::new("", Vec::new(), 10)
        .with_filter("label = 'alpha'")
        .with_output_fields(vec!["*".to_string()]);
    let filter_star_results = col.query(q_filter_star).unwrap();
    assert_eq!(filter_star_results.len(), 1);
    assert_eq!(filter_star_results[0].pk, "d1");
    assert!(filter_star_results[0].fields.contains_key("label"));
    assert!(filter_star_results[0].fields.contains_key("category"));

    // selecting a non-existent output field is an error.
    let q_bad_out = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["label".to_string(), "not_exist_field".to_string()]);
    let err = col.query(q_bad_out).unwrap_err();
    assert!(err.message.contains("not defined in schema"));

    // Even when "*" is present, explicit non-existent fields still error.
    let q_bad_out_star = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 1)
        .with_output_fields(vec!["*".to_string(), "not_exist_field".to_string()]);
    let err = col.query(q_bad_out_star).unwrap_err();
    assert!(err.message.contains("not defined in schema"));

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
