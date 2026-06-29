mod common;
use common::*;

// ── Concurrent reads ──────────────────────────────────────────────────────────

#[test]
fn test_concurrent_reads() {
    let path = temp_dir("concurrent");
    let schema = basic_schema(4);
    let col =
        Arc::new(Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap());

    col.insert(vec![
        make_doc("d1", vec![1.0, 0.0, 0.0, 0.0], "a"),
        make_doc("d2", vec![0.0, 1.0, 0.0, 0.0], "b"),
    ])
    .unwrap();

    // Spawn 4 concurrent query threads
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let col_clone = col.clone();
            std::thread::spawn(move || {
                let q = VectorQuery::new("emb", vec![1.0, 0.0, 0.0, 0.0], 2);
                let results = col_clone.query(q).unwrap();
                assert!(!results.is_empty());
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}

#[test]
fn test_high_concurrency_queries_do_not_deadlock() {
    let path = temp_dir("concurrent_high");
    let schema = basic_schema(16);
    let col =
        Arc::new(Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap());

    // Create one persisted segment and leave some docs in the writing segment so
    // each query touches both paths.
    let docs: Vec<Doc> = (0..200)
        .map(|i| {
            let mut v = vec![0.0f32; 16];
            v[i % 16] = 1.0;
            make_doc(&format!("p{}", i), v, if i % 2 == 0 { "a" } else { "b" })
        })
        .collect();
    col.insert(docs).unwrap();
    col.flush().unwrap();

    let docs2: Vec<Doc> = (200..260)
        .map(|i| {
            let mut v = vec![0.0f32; 16];
            v[i % 16] = 1.0;
            make_doc(&format!("w{}", i), v, if i % 2 == 0 { "a" } else { "b" })
        })
        .collect();
    col.insert(docs2).unwrap();

    let threads = 16usize;
    let iters = 25usize;
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let col_clone = col.clone();
            std::thread::spawn(move || {
                for i in 0..iters {
                    let mut q = vec![0.0f32; 16];
                    q[(t + i) % 16] = 1.0;
                    let query = VectorQuery::new("emb", q, 10).with_filter("label = 'a'");
                    let results = col_clone.query(query).unwrap();
                    assert!(!results.is_empty());
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    drop(col);
    std::fs::remove_dir_all(&path).ok();
}
