mod common;
use common::*;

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
        ])
        .unwrap();
        col.flush().unwrap();
        col.delete(vec!["d2".to_string()]).unwrap();
        // Drop without flushing — d2's delete is in the WAL
    }

    // Reopen — WAL replay must restore the delete
    let col = Collection::open(&path, CollectionOptions::default()).unwrap();
    assert_eq!(
        col.stats().unwrap().doc_count,
        2,
        "deleted doc should not count"
    );

    let q = VectorQuery::new("emb", vec![0.0, 1.0, 0.0, 0.0], 3);
    let results = col.query(q).unwrap();
    assert!(
        results.iter().all(|d| d.pk != "d2"),
        "d2 must not appear after WAL delete replay"
    );

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
