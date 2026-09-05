use super::*;
use crate::runner::{
    apply_correction_target_resolution_response, apply_extractor, apply_prepared_extractor,
    apply_prepared_extractor_with_embeddings, apply_slot_binding_response, attach_ontology,
    canonical_slot_part, clear_repair_slot_references, confirmed_lifecycle_repair_slot_candidates,
    correction_target_resolution_request, dependency_rule_repair_request,
    dependency_rule_repair_verification_request, drop_dependency_rule_repair_self_loops,
    drop_dependency_rule_repair_unproven_bindings, extractor_prompt_version, extractor_request,
    extractor_request_with_catalog, grounded_lifecycle_repair_recoveries,
    identity_extractor_request, ingest_case, lifecycle_repair_grounded_recovery_request,
    lifecycle_repair_plan, lifecycle_repair_slot_confirmation_request,
    lifecycle_repair_verification_request, local_task_type, merge_dependency_rule_repair_response,
    merge_lifecycle_repair_response, normalize_extractor_local_rule_slots,
    partition_state_selections, prepare_dependency_rule_repair, prepare_extractor,
    repairable_trigger_slots, rerank_request, retain_durable_rule_bindings,
    retain_state_selector_candidate_neighborhood, run_bench_case_output, select_state_slots,
    slot_binding_request, uncovered_same_subject_slot_ids, validate_write_policy,
    PreparedDependencyRuleRepair, PreparedExtractor, PreparedLifecycleRepair,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static BENCH_TEST_MUTEX: Mutex<()> = Mutex::new(());

fn lifecycle_repair_slot_candidates(authority: &Value, repair_response: &Value) -> Vec<Value> {
    lifecycle_repair_verification_request(authority, repair_response)["candidates"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

fn temp_dir(name: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "finch_memory_bench_{name}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn reader_command(root: &Path) -> String {
    let path = root.join("reader.py");
    fs::write(
        &path,
        r#"import json
import sys

request = json.load(sys.stdin)
memory_ids = request.get("memory_ids", [])
citations = memory_ids[:1]
notes = [
    {"memory_id": citations[0], "note": request.get("question", "")}
] if citations else []
print(json.dumps({
    "evidence_notes": notes,
    "answer": request.get("question", ""),
    "citations": citations,
    "confidence": "high",
}, ensure_ascii=False))
"#,
    )
    .unwrap();
    format!("python3 {}", path.display())
}

mod adapters;
mod artifacts;
mod bindings;
mod extractor;
mod hybrid_source;
mod leakage;
mod official;
mod rules;
mod runner;
