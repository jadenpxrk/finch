use super::*;

const RULE_ID: &str = "rule_owner_reviewer_window";

/// A store whose owner-to-reviewer rule is in force from 10 to 20, with an owner claim valid
/// from `trigger_from_ms`.
fn windowed_rule_store(name: &str, trigger_from_ms: i64) -> EvidencedStore {
    let store = EvidencedStore::create(&temp_dir(name), 3).unwrap();
    let mut rule = make_derived_rule_inputs();
    rule.id = Some(RULE_ID.to_string());
    rule.valid_from_ms = Some(10);
    rule.valid_to_ms = Some(20);
    store.add_rule(rule).unwrap();
    let owner = make_claim(
        &scope(),
        "claim_owner_window",
        "project",
        "owner",
        Some("Dana"),
        trigger_from_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    store.append_claim(&owner, None).unwrap();
    store
}

/// Whether an answer-ready read at `at_ms` carries the rule's derived reviewer.
fn read_shows_derived_reviewer(store: &MemoryStore, at_ms: i64) -> bool {
    let projection = store
        .project_answer_ready_state(
            &scope(),
            &answer_request(
                "rule-window",
                "project owner reviewer",
                &[],
                20,
                0,
                Some(at_ms),
            ),
        )
        .unwrap();
    let derived_claim = projection.claims.iter().any(|claim| {
        claim.predicate.as_deref() == Some("reviewer")
            && claim.object_value.as_deref() == Some("Dana")
    });
    let rule_applied = projection
        .rule_outcomes
        .iter()
        .any(|outcome| outcome.rule_id == RULE_ID && outcome.status.is_applied());
    assert_eq!(
        derived_claim, rule_applied,
        "at {at_ms}: claims={:?} outcomes={:?}",
        projection.claims, projection.rule_outcomes
    );
    derived_claim
}

#[test]
fn read_time_rules_are_evaluated_at_the_read_time() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = windowed_rule_store("rule_time_read_time", 5);

    assert!(!read_shows_derived_reviewer(&store, 30));
    assert!(read_shows_derived_reviewer(&store, 15));
}

#[test]
fn read_after_a_rule_ends_does_not_show_its_derivation() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = windowed_rule_store("rule_time_rule_ended", 12);

    assert!(!read_shows_derived_reviewer(&store, 30));
    assert!(read_shows_derived_reviewer(&store, 15));
}

/// The stored current reviewers at `at_ms`, as (value, valid_from_ms).
fn stored_reviewers(store: &MemoryStore, at_ms: i64) -> Vec<(Option<String>, Option<i64>)> {
    store
        .scan_current_claims(&scope(), usize::MAX, Some(at_ms))
        .unwrap()
        .into_iter()
        .filter(|claim| claim.predicate.as_deref() == Some("reviewer"))
        .map(|claim| (claim.object_value, claim.valid_from_ms))
        .collect()
}

fn owner_claim(id: &str, value: &str, from_ms: i64) -> ClaimRecord {
    make_claim(
        &scope(),
        id,
        "project",
        "owner",
        Some(value),
        from_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    )
}

/// A rule in force from 0 to 20, over an owner that is "ana" from 10 and "dana" from 30.
fn rule_over_older_owner() -> (RuleInput, [ClaimRecord; 2]) {
    let mut rule = make_derived_rule_inputs();
    rule.valid_from_ms = Some(0);
    rule.valid_to_ms = Some(20);
    (
        rule,
        [
            owner_claim("claim_owner_ana", "ana", 10),
            owner_claim("claim_owner_dana", "dana", 30),
        ],
    )
}

#[test]
fn add_rule_derives_from_a_trigger_value_that_a_later_claim_replaced() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("rule_older_trigger_single"), 3).unwrap();
    let (rule, owners) = rule_over_older_owner();
    for owner in &owners {
        store.append_claim(owner, None).unwrap();
    }
    store.add_rule(rule).unwrap();

    assert_eq!(
        stored_reviewers(&store, 15),
        vec![(Some("ana".to_string()), Some(10))]
    );
}

#[test]
fn batch_rule_derives_from_a_trigger_value_that_a_later_claim_replaced() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("rule_older_trigger_batch"), 3).unwrap();
    let (rule, owners) = rule_over_older_owner();
    for owner in &owners {
        store.append_claim(owner, None).unwrap();
    }
    store
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope(),
            transaction_time_ms: 40,
            propagation_seed: "rule-after-owners".to_string(),
            max_rule_hops: 8,
            claims: Vec::new(),
            entities: Vec::new(),
            rules: vec![rule],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    assert_eq!(
        stored_reviewers(&store, 15),
        vec![(Some("ana".to_string()), Some(10))]
    );
}

#[test]
fn a_claim_written_after_its_rule_derives_from_the_rule_start_like_the_reverse_order() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let owner = owner_claim("claim_owner_ana", "ana", 10);
    let mut rule = make_derived_rule_inputs();
    rule.valid_from_ms = Some(20);

    let claim_first = EvidencedStore::create(&temp_dir("rule_start_claim_first"), 3).unwrap();
    claim_first.append_claim(&owner, None).unwrap();
    claim_first.add_rule(rule.clone()).unwrap();
    let rule_first = EvidencedStore::create(&temp_dir("rule_start_rule_first"), 3).unwrap();
    rule_first.add_rule(rule.clone()).unwrap();
    rule_first.append_claim(&owner, None).unwrap();
    let rule_then_batch = EvidencedStore::create(&temp_dir("rule_start_then_batch"), 3).unwrap();
    rule_then_batch.add_rule(rule).unwrap();
    rule_then_batch
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope(),
            transaction_time_ms: 30,
            propagation_seed: "claim-after-rule".to_string(),
            max_rule_hops: 8,
            claims: vec![owner],
            entities: Vec::new(),
            rules: Vec::new(),
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();

    let expected = vec![(Some("ana".to_string()), Some(20))];
    assert_eq!(stored_reviewers(&claim_first, 25), expected);
    assert_eq!(stored_reviewers(&rule_first, 25), expected);
    assert_eq!(stored_reviewers(&rule_then_batch, 25), expected);
}

#[test]
fn a_stored_correction_ends_what_a_rule_derives_from_a_later_written_claim() {
    // The owner slot is retracted at 50 while it holds no value; "dana", written later, holds
    // from 20 on, so the retract ends "dana" and the reviewer the rule derives from it.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    for appended in [false, true] {
        let store = EvidencedStore::create(&temp_dir("rule_late_claim_correction"), 3).unwrap();
        store.add_rule(make_derived_rule_inputs()).unwrap();
        let mut ana = owner_claim("claim_owner_ana", "ana", 10);
        ana.valid_to_ms = Some(15);
        store.append_claim(&ana, None).unwrap();
        let mut retract = claim_correction(
            &scope(),
            CorrectionOperation::Retract,
            "claim_owner_ana",
            50,
        );
        retract.target_ids.clear();
        retract.target_match = CorrectionTargetMatch::CanonicalSlot;
        retract.target_subject_key = Some(canonical_slot_part("project"));
        retract.target_predicate_key = Some(canonical_slot_part("owner"));
        store.add_correction(&retract).unwrap();
        let dana = owner_claim("claim_owner_dana", "dana", 20);
        if appended {
            store.append_claim(&dana, None).unwrap();
        } else {
            store
                .apply_state_mutation_batch(StateMutationBatch {
                    extraction_job: None,
                    scope: scope(),
                    transaction_time_ms: 40,
                    propagation_seed: "late-owner".to_string(),
                    max_rule_hops: 8,
                    claims: vec![dana],
                    entities: Vec::new(),
                    rules: Vec::new(),
                    slot_aliases: Vec::new(),
                    corrections: Vec::new(),
                })
                .unwrap();
        }
        let reviewer_states_at = |at_ms: i64| {
            store
                .scan_state_records(&scope(), state_scan(usize::MAX, Some(at_ms)))
                .unwrap()
                .into_iter()
                .filter(|record| record.predicate.as_deref() == Some("reviewer"))
                .map(|record| (record.state_kind, record.object_value))
                .collect::<Vec<_>>()
        };

        assert_eq!(
            reviewer_states_at(30),
            [(StateRecordKind::Derived, Some("dana".to_string()))],
            "appended: {appended}"
        );
        assert!(
            reviewer_states_at(60)
                .iter()
                .all(|(_, value)| value.as_deref() != Some("dana")),
            "appended: {appended}: {:?}",
            reviewer_states_at(60)
        );
    }
}

/// The reviewer state records at `at_ms`, as (kind, value).
fn reviewer_states_at(store: &MemoryStore, at_ms: i64) -> Vec<(StateRecordKind, Option<String>)> {
    predicate_states_at(store, "reviewer", at_ms)
}

/// The state records of `predicate` at `at_ms`, as (kind, value).
fn predicate_states_at(
    store: &MemoryStore,
    predicate: &str,
    at_ms: i64,
) -> Vec<(StateRecordKind, Option<String>)> {
    store
        .scan_state_records(&scope(), state_scan(usize::MAX, Some(at_ms)))
        .unwrap()
        .into_iter()
        .filter(|record| record.predicate.as_deref() == Some(predicate))
        .map(|record| (record.state_kind, record.object_value))
        .collect()
}

#[test]
fn a_rule_without_a_start_derives_from_each_trigger_value_in_a_batch_and_in_add_rule() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut rule = make_derived_rule_inputs();
    rule.valid_from_ms = None;
    let derived = |value: &str| vec![(StateRecordKind::Derived, Some(value.to_string()))];

    let batch = EvidencedStore::create(&temp_dir("open_rule_batch"), 3).unwrap();
    batch
        .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
        .unwrap();
    batch
        .apply_state_mutation_batch(StateMutationBatch {
            extraction_job: None,
            scope: scope(),
            transaction_time_ms: 40,
            propagation_seed: "open-rule".to_string(),
            max_rule_hops: 8,
            claims: Vec::new(),
            entities: Vec::new(),
            rules: vec![rule.clone()],
            slot_aliases: Vec::new(),
            corrections: Vec::new(),
        })
        .unwrap();
    assert_eq!(reviewer_states_at(&batch, 15), derived("ana"));

    let single = EvidencedStore::create(&temp_dir("open_rule_single"), 3).unwrap();
    for owner in rule_over_older_owner().1 {
        single.append_claim(&owner, None).unwrap();
    }
    single.add_rule(rule).unwrap();
    assert_eq!(reviewer_states_at(&single, 15), derived("ana"));
    assert_eq!(reviewer_states_at(&single, 35), derived("dana"));
}

#[test]
fn a_rule_that_starts_after_a_derived_trigger_value_fires_at_its_start() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut approver = make_derived_rule_inputs();
    approver.id = Some("rule_reviewer_approver".to_string());
    approver.trigger_predicate_key = "reviewer".to_string();
    approver.trigger_predicate = Some("reviewer".to_string());
    approver.target_predicate_key = "approver".to_string();
    approver.target_predicate = Some("approver".to_string());
    approver.valid_from_ms = Some(20);
    let approvers = |store: &MemoryStore| {
        store
            .scan_current_claims(&scope(), usize::MAX, Some(25))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.predicate.as_deref() == Some("approver"))
            .map(|claim| (claim.object_value, claim.valid_from_ms))
            .collect::<Vec<_>>()
    };
    let owner = owner_claim("claim_owner_ana", "ana", 10);
    let expected = vec![(Some("ana".to_string()), Some(20))];

    for batch in [false, true] {
        let store = EvidencedStore::create(&temp_dir("late_rule_on_derived"), 3).unwrap();
        store.add_rule(make_derived_rule_inputs()).unwrap();
        store.add_rule(approver.clone()).unwrap();
        if batch {
            store
                .apply_state_mutation_batch(StateMutationBatch {
                    extraction_job: None,
                    scope: scope(),
                    transaction_time_ms: 40,
                    propagation_seed: "owner-after-rules".to_string(),
                    max_rule_hops: 8,
                    claims: vec![owner.clone()],
                    entities: Vec::new(),
                    rules: Vec::new(),
                    slot_aliases: Vec::new(),
                    corrections: Vec::new(),
                })
                .unwrap();
        } else {
            store.append_claim(&owner, None).unwrap();
        }
        assert_eq!(approvers(&store), expected, "batch: {batch}");
    }
}

#[test]
fn a_chain_of_later_starting_rules_fires_at_each_start_in_every_write_order() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut reviewer = make_derived_rule_inputs();
    reviewer.valid_from_ms = Some(20);
    let mut approver = make_derived_rule_inputs();
    approver.id = Some("rule_reviewer_approver".to_string());
    approver.trigger_predicate_key = "reviewer".to_string();
    approver.trigger_predicate = Some("reviewer".to_string());
    approver.target_predicate_key = "approver".to_string();
    approver.target_predicate = Some("approver".to_string());
    approver.valid_from_ms = Some(30);
    let owner = owner_claim("claim_owner_ana", "ana", 10);
    let approvers = |store: &MemoryStore| {
        store
            .scan_current_claims(&scope(), usize::MAX, Some(35))
            .unwrap()
            .into_iter()
            .filter(|claim| claim.predicate.as_deref() == Some("approver"))
            .map(|claim| (claim.object_value, claim.valid_from_ms))
            .collect::<Vec<_>>()
    };
    let expected = vec![(Some("ana".to_string()), Some(30))];

    for order in ["claim_last", "reviewer_rule_last", "batch_claim"] {
        let store = EvidencedStore::create(&temp_dir("late_rule_chain"), 3).unwrap();
        match order {
            "claim_last" => {
                store.add_rule(reviewer.clone()).unwrap();
                store.add_rule(approver.clone()).unwrap();
                store.append_claim(&owner, None).unwrap();
            }
            "reviewer_rule_last" => {
                store.append_claim(&owner, None).unwrap();
                store.add_rule(approver.clone()).unwrap();
                store.add_rule(reviewer.clone()).unwrap();
            }
            _ => {
                store.add_rule(reviewer.clone()).unwrap();
                store.add_rule(approver.clone()).unwrap();
                store
                    .apply_state_mutation_batch(StateMutationBatch {
                        extraction_job: None,
                        scope: scope(),
                        transaction_time_ms: 40,
                        propagation_seed: "owner-after-rule-chain".to_string(),
                        max_rule_hops: 8,
                        claims: vec![owner.clone()],
                        entities: Vec::new(),
                        rules: Vec::new(),
                        slot_aliases: Vec::new(),
                        corrections: Vec::new(),
                    })
                    .unwrap();
            }
        }
        assert_eq!(approvers(&store), expected, "order: {order}");
    }
}

/// The reviewer-to-approver rule, in force from `from_ms`.
fn approver_rule(from_ms: i64) -> RuleInput {
    let mut approver = make_derived_rule_inputs();
    approver.id = Some("rule_reviewer_approver".to_string());
    approver.trigger_predicate_key = "reviewer".to_string();
    approver.trigger_predicate = Some("reviewer".to_string());
    approver.target_predicate_key = "approver".to_string();
    approver.target_predicate = Some("approver".to_string());
    approver.valid_from_ms = Some(from_ms);
    approver
}

#[test]
fn a_later_starting_rule_fires_on_the_trigger_claims_current_at_its_start() {
    // The owner "ana" ends at 25, after the reviewer rule starts and before the approver rule.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut reviewer = make_derived_rule_inputs();
    reviewer.valid_from_ms = Some(20);
    let mut mismatches = Vec::new();
    for (retracted, rules_first) in [(true, false), (false, false), (true, true), (false, true)] {
        let store = EvidencedStore::create(&temp_dir("late_rule_current_trigger"), 3).unwrap();
        if rules_first {
            store.add_rule(reviewer.clone()).unwrap();
            store.add_rule(approver_rule(30)).unwrap();
        }
        store
            .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
            .unwrap();
        let expected = if retracted {
            store
                .add_correction(&claim_correction(
                    &scope(),
                    CorrectionOperation::Retract,
                    "claim_owner_ana",
                    25,
                ))
                .unwrap();
            Vec::new()
        } else {
            store
                .append_claim(&owner_claim("claim_owner_bea", "bea", 25), None)
                .unwrap();
            vec![(StateRecordKind::Derived, Some("bea".to_string()))]
        };
        if !rules_first {
            store.add_rule(approver_rule(30)).unwrap();
            store.add_rule(reviewer.clone()).unwrap();
        }

        let approvers = predicate_states_at(&store, "approver", 35)
            .into_iter()
            .filter(|(kind, _)| *kind != StateRecordKind::Unsupported)
            .collect::<Vec<_>>();
        if approvers != expected {
            mismatches.push((retracted, rules_first, approvers));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_restore_before_a_rule_start_fires_the_rule_at_its_start() {
    // "ana" is retracted at 15 and restored at 20, so the reviewer rule finds her at its start.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut reviewer = make_derived_rule_inputs();
    reviewer.valid_from_ms = Some(30);
    let restore = claim_correction(
        &scope(),
        CorrectionOperation::Restore,
        "claim_owner_ana",
        20,
    );

    let mut mismatches = Vec::new();
    for batch in [false, true] {
        let store = EvidencedStore::create(&temp_dir("restore_before_rule"), 3).unwrap();
        store.add_rule(reviewer.clone()).unwrap();
        let mut retract = claim_correction(
            &scope(),
            CorrectionOperation::Retract,
            "claim_owner_ana",
            15,
        );
        retract.target_ids.clear();
        retract.target_match = CorrectionTargetMatch::CanonicalSlot;
        retract.target_subject_key = Some(canonical_slot_part("project"));
        retract.target_predicate_key = Some(canonical_slot_part("owner"));
        store.add_correction(&retract).unwrap();
        store
            .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
            .unwrap();
        assert_eq!(reviewer_states_at(&store, 35), [], "batch: {batch}");
        if batch {
            store
                .apply_state_mutation_batch(StateMutationBatch {
                    extraction_job: None,
                    scope: scope(),
                    transaction_time_ms: 40,
                    propagation_seed: "restore-before-rule".to_string(),
                    max_rule_hops: 8,
                    claims: Vec::new(),
                    entities: Vec::new(),
                    rules: Vec::new(),
                    slot_aliases: Vec::new(),
                    corrections: vec![restore.clone()],
                })
                .unwrap();
        } else {
            store.add_correction(&restore).unwrap();
        }
        let reviewers = reviewer_states_at(&store, 35);
        if reviewers != [(StateRecordKind::Derived, Some("ana".to_string()))] {
            mismatches.push((batch, reviewers));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_batch_fires_a_later_starting_rule_on_the_trigger_its_earlier_boundary_derives() {
    // Reviewer "ana", derived at 20, follows the reviewer "zed" written at 5, in one batch or not.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let zed = make_claim(
        &scope(),
        "claim_reviewer_zed",
        "project",
        "reviewer",
        Some("zed"),
        5,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let claims = vec![zed, owner_claim("claim_owner_ana", "ana", 20)];
    let mut mismatches = Vec::new();
    for batch in [true, false] {
        let store = EvidencedStore::create(&temp_dir("batch_late_rule_derived"), 3).unwrap();
        store.add_rule(make_derived_rule_inputs()).unwrap();
        store.add_rule(approver_rule(30)).unwrap();
        if batch {
            store
                .apply_state_mutation_batch(StateMutationBatch {
                    extraction_job: None,
                    scope: scope(),
                    transaction_time_ms: 40,
                    propagation_seed: "reviewer-then-owner".to_string(),
                    max_rule_hops: 8,
                    claims: claims.clone(),
                    entities: Vec::new(),
                    rules: Vec::new(),
                    slot_aliases: Vec::new(),
                    corrections: Vec::new(),
                })
                .unwrap();
        } else {
            for claim in &claims {
                store.append_claim(claim, None).unwrap();
            }
        }
        let approvers = predicate_states_at(&store, "approver", 35);
        if approvers != [(StateRecordKind::Derived, Some("ana".to_string()))] {
            mismatches.push((batch, approvers));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_correction_before_a_rule_start_fires_the_rule_on_the_corrected_trigger() {
    // "ana" is replaced by "bea" or retracted at 20, before the reviewer rule starts at 30.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut reviewer = make_derived_rule_inputs();
    reviewer.valid_from_ms = Some(30);
    let mut mismatches = Vec::new();
    for operation in [CorrectionOperation::Replace, CorrectionOperation::Retract] {
        let store = EvidencedStore::create(&temp_dir("correction_before_rule"), 3).unwrap();
        store.add_rule(reviewer.clone()).unwrap();
        store
            .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
            .unwrap();
        let mut correction = claim_correction(&scope(), operation, "claim_owner_ana", 20);
        let expected = if operation == CorrectionOperation::Replace {
            correction.new_value = Some("bea".to_string());
            vec![(StateRecordKind::Derived, Some("bea".to_string()))]
        } else {
            Vec::new()
        };
        store.add_correction(&correction).unwrap();
        let reviewers = reviewer_states_at(&store, 35)
            .into_iter()
            .filter(|(kind, _)| *kind != StateRecordKind::Unsupported)
            .collect::<Vec<_>>();
        if reviewers != expected {
            mismatches.push((operation, reviewers));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

/// The derived state records of `predicate` at `at_ms`, by value.
fn derived_values_at(store: &MemoryStore, predicate: &str, at_ms: i64) -> Vec<Option<String>> {
    predicate_states_at(store, predicate, at_ms)
        .into_iter()
        .filter(|(kind, _)| *kind == StateRecordKind::Derived)
        .map(|(_, value)| value)
        .collect()
}

/// A batch of `rules` and `corrections` alone.
fn rules_and_corrections_batch(
    rules: Vec<RuleInput>,
    corrections: Vec<CorrectionRecord>,
) -> StateMutationBatch {
    StateMutationBatch {
        extraction_job: None,
        scope: scope(),
        transaction_time_ms: 40,
        propagation_seed: "rules-and-corrections".to_string(),
        max_rule_hops: 8,
        claims: Vec::new(),
        entities: Vec::new(),
        rules,
        slot_aliases: Vec::new(),
        corrections,
    }
}

#[test]
fn a_stored_retract_at_a_later_rule_start_ends_the_chain_a_written_claim_starts() {
    // The owner slot is retracted at 20, where the approver rule starts.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("retract_at_rule_start"), 3).unwrap();
    store.add_rule(make_derived_rule_inputs()).unwrap();
    store.add_rule(approver_rule(20)).unwrap();
    let mut retract = claim_correction(
        &scope(),
        CorrectionOperation::Retract,
        "claim_owner_ana",
        20,
    );
    retract.target_ids.clear();
    retract.target_match = CorrectionTargetMatch::CanonicalSlot;
    retract.target_subject_key = Some(canonical_slot_part("project"));
    retract.target_predicate_key = Some(canonical_slot_part("owner"));
    store.add_correction(&retract).unwrap();
    store
        .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
        .unwrap();

    assert_eq!(
        derived_values_at(&store, "reviewer", 15),
        [Some("ana".to_string())]
    );
    assert_eq!(
        (
            derived_values_at(&store, "reviewer", 25),
            derived_values_at(&store, "approver", 25)
        ),
        (Vec::new(), Vec::new())
    );
}

#[test]
fn a_forget_before_a_claim_starts_ends_what_a_later_rule_derives_from_it() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut reviewer = make_derived_rule_inputs();
    reviewer.valid_from_ms = Some(30);
    let forget = claim_correction(&scope(), CorrectionOperation::Forget, "claim_owner_bea", 15);
    let mut mismatches = Vec::new();
    for batch in [false, true] {
        let store = EvidencedStore::create(&temp_dir("forget_before_claim_start"), 3).unwrap();
        store.add_rule(reviewer.clone()).unwrap();
        store
            .append_claim(&owner_claim("claim_owner_bea", "bea", 20), None)
            .unwrap();
        assert_eq!(
            derived_values_at(&store, "reviewer", 35),
            [Some("bea".to_string())]
        );
        if batch {
            store
                .apply_state_mutation_batch(rules_and_corrections_batch(
                    Vec::new(),
                    vec![forget.clone()],
                ))
                .unwrap();
        } else {
            store.add_correction(&forget).unwrap();
        }
        for at_ms in [Some(35), None] {
            let reviewers = store
                .scan_state_records(&scope(), state_scan(usize::MAX, at_ms))
                .unwrap()
                .into_iter()
                .filter(|record| record.predicate.as_deref() == Some("reviewer"))
                .filter(|record| record.state_kind == StateRecordKind::Derived)
                .map(|record| record.object_value)
                .collect::<Vec<_>>();
            if !reviewers.is_empty() {
                mismatches.push((batch, at_ms, reviewers));
            }
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_restore_after_a_retract_derives_through_two_later_starting_rules() {
    // "ana" is retracted at 15 and restored at 18, before the reviewer rule starts at 20.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("restore_two_late_rules"), 3).unwrap();
    let mut reviewer = make_derived_rule_inputs();
    reviewer.valid_from_ms = Some(20);
    store.add_rule(reviewer).unwrap();
    store.add_rule(approver_rule(30)).unwrap();
    store
        .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
        .unwrap();
    for (operation, at_ms) in [
        (CorrectionOperation::Retract, 15),
        (CorrectionOperation::Restore, 18),
    ] {
        store
            .add_correction(&claim_correction(
                &scope(),
                operation,
                "claim_owner_ana",
                at_ms,
            ))
            .unwrap();
    }

    let ana = vec![(StateRecordKind::Derived, Some("ana".to_string()))];
    assert_eq!(
        (
            predicate_states_at(&store, "reviewer", 35),
            predicate_states_at(&store, "approver", 35)
        ),
        (ana.clone(), ana)
    );
}

/// An on-change rule from a project slot to the team plan, in force from 0.
fn plan_rule(id: &str, trigger_predicate: &str, action: RuleAction) -> RuleInput {
    let mut rule = make_derived_rule_inputs();
    rule.id = Some(id.to_string());
    rule.trigger_predicate_key = trigger_predicate.to_string();
    rule.trigger_predicate = Some(trigger_predicate.to_string());
    rule.target_subject_key = "team".to_string();
    rule.target_subject = Some("team".to_string());
    rule.target_predicate_key = "plan".to_string();
    rule.target_predicate = Some("plan".to_string());
    rule.activation = RuleActivation::OnChange;
    rule.action = action;
    rule
}

#[test]
fn a_rule_that_adopts_a_new_sibling_trigger_fires_on_it_in_add_rule_and_in_a_batch() {
    // The derivation watches "funding", which no claim carries, until the mark on "budget" arrives.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let derive = plan_rule("rule_funding_plan", "funding", RuleAction::DeriveValue);
    let mut mark = plan_rule("rule_budget_plan", "budget", RuleAction::MarkUnsupported);
    mark.valid_to_ms = Some(15);
    let budget = |id: &str, value: &str, from_ms: i64| {
        make_claim(
            &scope(),
            id,
            "project",
            "budget",
            Some(value),
            from_ms,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    let mut mismatches = Vec::new();
    for batch in [false, true] {
        let store = EvidencedStore::create(&temp_dir("adopted_sibling_trigger"), 3).unwrap();
        store
            .append_claim(&budget("claim_budget_10k", "10k", 10), None)
            .unwrap();
        store
            .append_claim(&budget("claim_budget_20k", "20k", 20), None)
            .unwrap();
        store.add_rule(derive.clone()).unwrap();
        if batch {
            store
                .apply_state_mutation_batch(rules_and_corrections_batch(
                    vec![mark.clone()],
                    Vec::new(),
                ))
                .unwrap();
        } else {
            store.add_rule(mark.clone()).unwrap();
        }
        let plans = derived_values_at(&store, "plan", 25);
        if plans != [Some("20k".to_string())] {
            mismatches.push((batch, plans));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_continuous_derivation_ends_when_its_trigger_ends_beside_an_on_change_mark() {
    // Each case is (derivation start, mark start, operation, correction time) over "ana" from 10.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut mismatches = Vec::new();
    for (derive_from, mark_from, operation, at_ms) in [
        (0, 25, CorrectionOperation::Retract, 20),
        (20, 0, CorrectionOperation::Retract, 15),
        (0, 0, CorrectionOperation::Forget, 10),
        (0, 0, CorrectionOperation::Retract, 10),
    ] {
        let store = EvidencedStore::create(&temp_dir("derivation_beside_mark"), 3).unwrap();
        let mut derive = make_derived_rule_inputs();
        derive.valid_from_ms = Some(derive_from);
        let mut mark = make_derived_rule_inputs();
        mark.id = Some("rule_owner_reviewer_mark".to_string());
        mark.activation = RuleActivation::OnChange;
        mark.action = RuleAction::MarkUnsupported;
        mark.valid_from_ms = Some(mark_from);
        store.add_rule(derive).unwrap();
        store.add_rule(mark).unwrap();
        store
            .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
            .unwrap();
        assert_eq!(
            derived_values_at(&store, "reviewer", 30),
            [Some("ana".to_string())]
        );
        store
            .add_correction(&claim_correction(
                &scope(),
                operation,
                "claim_owner_ana",
                at_ms,
            ))
            .unwrap();
        let reviewers = derived_values_at(&store, "reviewer", 30);
        if !reviewers.is_empty() {
            mismatches.push((derive_from, mark_from, operation, reviewers));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_retract_ends_a_derivation_that_follows_an_on_change_sibling_derivation() {
    // Each case is (continuous start, on-change start, operation, correction time) over "ana"
    // from 10. The on-change derivation sorts first and finds no prior value.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut mismatches = Vec::new();
    for (continuous_from, on_change_from, operation, at_ms) in [
        (0, 25, CorrectionOperation::Retract, 20),
        (20, 0, CorrectionOperation::Retract, 15),
        (0, 0, CorrectionOperation::Forget, 10),
        (0, 0, CorrectionOperation::Retract, 10),
        (0, 0, CorrectionOperation::Retract, 20),
    ] {
        let store = EvidencedStore::create(&temp_dir("sibling_derivations"), 3).unwrap();
        let mut on_change = make_derived_rule_inputs();
        on_change.id = Some("rule_a_owner_reviewer".to_string());
        on_change.activation = RuleActivation::OnChange;
        on_change.valid_from_ms = Some(on_change_from);
        let mut continuous = make_derived_rule_inputs();
        continuous.id = Some("rule_b_owner_reviewer".to_string());
        continuous.valid_from_ms = Some(continuous_from);
        store.add_rule(on_change).unwrap();
        store.add_rule(continuous).unwrap();
        store
            .append_claim(&owner_claim("claim_owner_ana", "ana", 10), None)
            .unwrap();
        assert_eq!(
            derived_values_at(&store, "reviewer", 30),
            [Some("ana".to_string())]
        );
        store
            .add_correction(&claim_correction(
                &scope(),
                operation,
                "claim_owner_ana",
                at_ms,
            ))
            .unwrap();
        let reviewers = derived_values_at(&store, "reviewer", 30);
        if !reviewers.is_empty() {
            mismatches.push((continuous_from, on_change_from, operation, reviewers));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_rule_that_moves_back_to_its_own_trigger_retires_what_it_derived_on_the_sibling_trigger() {
    // The derivation adopts the budget trigger of the mark, and derives "20k". A funding claim,
    // or a second mark with evidence, moves the derivation back to the funding trigger. A
    // retired derived value leaves an unsupported state, which the comparison leaves out.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let derive = || plan_rule("rule_funding_plan", "funding", RuleAction::DeriveValue);
    let mark = || plan_rule("rule_budget_plan", "budget", RuleAction::MarkUnsupported);
    let second_mark = || plan_rule("rule_scope_plan", "scope", RuleAction::MarkUnsupported);
    let project = |id: &str, predicate: &str, value: &str, from_ms: i64| {
        make_claim(
            &scope(),
            id,
            "project",
            predicate,
            Some(value),
            from_ms,
            (ClaimKind::Fact, ClaimPolarity::Affirmative),
        )
    };
    let funding = || project("claim_funding_5k", "funding", "5k", 30);
    let plans = |store: &MemoryStore| {
        [Some(25), Some(35), None]
            .map(|at_ms| {
                store
                    .scan_state_records(&scope(), state_scan(usize::MAX, at_ms))
                    .unwrap()
                    .into_iter()
                    .filter(|record| record.predicate.as_deref() == Some("plan"))
                    .filter(|record| record.state_kind != StateRecordKind::Unsupported)
                    .map(|record| (at_ms, record.state_kind, record.object_value))
                    .collect::<Vec<_>>()
            })
            .concat()
    };
    let mut mismatches = Vec::new();
    for change in ["append_funding", "batch_funding", "add_second_mark"] {
        let store_with = |move_last: bool| {
            let store = EvidencedStore::create(&temp_dir("rule_moves_back"), 3).unwrap();
            store
                .append_claim(&project("claim_budget_10k", "budget", "10k", 10), None)
                .unwrap();
            store
                .append_claim(&project("claim_budget_20k", "budget", "20k", 20), None)
                .unwrap();
            store
                .append_claim(&project("claim_scope_small", "scope", "small", 5), None)
                .unwrap();
            store.add_rule(mark()).unwrap();
            let write_change = || match change {
                "append_funding" => store.append_claim(&funding(), None).unwrap(),
                "batch_funding" => {
                    let mut batch = rules_and_corrections_batch(Vec::new(), Vec::new());
                    batch.claims = vec![funding()];
                    store.apply_state_mutation_batch(batch).unwrap();
                }
                _ => drop(store.add_rule(second_mark()).unwrap()),
            };
            if !move_last {
                write_change();
            }
            store.add_rule(derive()).unwrap();
            if move_last {
                assert_eq!(
                    derived_values_at(&store, "plan", 25),
                    [Some("20k".to_string())]
                );
                write_change();
            }
            plans(&store)
        };
        let expected = store_with(false);
        let moved = store_with(true);
        if moved != expected {
            mismatches.push((change, moved, expected));
        }
    }
    assert_eq!(mismatches, Vec::new());
}

#[test]
fn a_derived_trigger_that_replaces_a_direct_one_at_a_later_rule_start_derives_in_any_order() {
    // The reviewer "carol" holds from 15 until the reviewer rule derives "ana" at 20; the approver
    // rule starts at 30, so it derives from "ana". A forget of the owner then acts the same in
    // both write orders.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let carol = make_claim(
        &scope(),
        "claim_reviewer_carol",
        "project",
        "reviewer",
        Some("carol"),
        15,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    );
    let ana = owner_claim("claim_owner_ana", "ana", 10);
    let states = |store: &MemoryStore| {
        [35, i64::MAX]
            .into_iter()
            .flat_map(|at_ms| {
                ["reviewer", "approver"].map(|predicate| {
                    let at = (at_ms != i64::MAX).then_some(at_ms);
                    let values = store
                        .scan_state_records(&scope(), state_scan(usize::MAX, at))
                        .unwrap()
                        .into_iter()
                        .filter(|record| record.predicate.as_deref() == Some(predicate))
                        .filter(|record| record.state_kind != StateRecordKind::Unsupported)
                        .map(|record| (record.state_kind, record.object_value))
                        .collect::<Vec<_>>();
                    (at, predicate, values)
                })
            })
            .collect::<Vec<_>>()
    };
    let expected = [Some(35), None]
        .into_iter()
        .flat_map(|at| {
            ["reviewer", "approver"].map(|predicate| {
                let ana = vec![(StateRecordKind::Derived, Some("ana".to_string()))];
                (at, predicate, ana)
            })
        })
        .collect::<Vec<_>>();
    let mut mismatches = Vec::new();
    let mut forgotten = Vec::new();
    for reviewer_first in [true, false] {
        let store = EvidencedStore::create(&temp_dir("derived_over_direct"), 3).unwrap();
        let mut reviewer = make_derived_rule_inputs();
        reviewer.valid_from_ms = Some(20);
        store.add_rule(reviewer).unwrap();
        store.add_rule(approver_rule(30)).unwrap();
        let claims = if reviewer_first {
            [&carol, &ana]
        } else {
            [&ana, &carol]
        };
        for claim in claims {
            store.append_claim(claim, None).unwrap();
        }
        let derived = states(&store);
        if derived != expected {
            mismatches.push((reviewer_first, "written", derived));
        }
        store
            .add_correction(&claim_correction(
                &scope(),
                CorrectionOperation::Forget,
                "claim_owner_ana",
                10,
            ))
            .unwrap();
        forgotten.push(states(&store));
    }
    assert_eq!(mismatches, Vec::new());
    assert_eq!(forgotten[0], forgotten[1]);
}
