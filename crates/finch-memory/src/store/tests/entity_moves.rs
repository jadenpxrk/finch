use super::*;

fn entity(id: &str, name: &str, aliases: &[&str], source_claim_id: &str) -> EntityInput {
    EntityInput {
        id: Some(id.to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        entity_type: "project".to_string(),
        canonical_name: name.to_string(),
        aliases: aliases.iter().map(|alias| alias.to_string()).collect(),
        source_claim_ids: vec![source_claim_id.to_string()],
        merge_parent_ids: Vec::new(),
        split_from_id: None,
        confidence: Some(1.0),
    }
}

fn batch(
    time: i64,
    claims: Vec<ClaimRecord>,
    entities: Vec<EntityInput>,
    rules: Vec<RuleInput>,
    corrections: Vec<CorrectionRecord>,
) -> StateMutationBatch {
    StateMutationBatch {
        extraction_job: None,
        scope: scope(),
        transaction_time_ms: time,
        propagation_seed: format!("batch-{time}"),
        max_rule_hops: 8,
        claims,
        entities,
        rules,
        slot_aliases: Vec::new(),
        corrections,
    }
}

fn fact(id: &str, subject: &str, predicate: &str, value: &str, at_ms: i64) -> ClaimRecord {
    make_claim(
        &scope(),
        id,
        subject,
        predicate,
        Some(value),
        at_ms,
        (ClaimKind::Fact, ClaimPolarity::Affirmative),
    )
}

/// A rule that derives `target_subject`'s `target_predicate` from `trigger_subject`'s
/// `trigger_predicate` at every valid time.
fn derive_rule(
    trigger_subject: &str,
    trigger_predicate: &str,
    target_subject: &str,
    target_predicate: &str,
) -> RuleInput {
    let mut rule = make_derived_rule_inputs();
    rule.id = Some(format!(
        "rule_{trigger_subject}_{trigger_predicate}_{target_predicate}"
    ));
    rule.trigger_subject_key = trigger_subject.to_string();
    rule.trigger_subject = Some(trigger_subject.to_string());
    rule.trigger_predicate_key = trigger_predicate.to_string();
    rule.trigger_predicate = Some(trigger_predicate.to_string());
    rule.target_subject_key = target_subject.to_string();
    rule.target_subject = Some(target_subject.to_string());
    rule.target_predicate_key = target_predicate.to_string();
    rule.target_predicate = Some(target_predicate.to_string());
    rule
}

/// A retraction at `at_ms` of every claim of `subject`'s `predicate` slot.
fn slot_retraction(subject: &str, predicate: &str, at_ms: i64) -> CorrectionRecord {
    let mut correction = crate::ingest::add_correction(
        CorrectionInput {
            id: Some(format!("correction_slot_{subject}_{predicate}_{at_ms}")),
            scope: scope(),
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            operation: CorrectionOperation::Retract,
            target_type: "claim".to_string(),
            target_ids: Vec::new(),
            target_selector: None,
            new_value: None,
            reason: None,
            actor: ActorKind::User,
            authority: CorrectionAuthority::User,
            effective_at_ms: Some(at_ms),
            applies_valid_from_ms: None,
            applies_valid_to_ms: None,
            cascade_policy: None,
            metadata_json: None,
        },
        at_ms,
    );
    correction.target_match = CorrectionTargetMatch::CanonicalSlot;
    correction.target_subject_key = Some(subject.to_string());
    correction.target_predicate_key = Some(predicate.to_string());
    correction.source_span_ids = vec![format!("span_{}", correction.id)];
    correction.source_episode_ids = vec![format!("ep_{}", correction.id)];
    correction
}

/// The kind, value, entity, members and rules of the active states of `predicate` at each time.
fn states_of(store: &MemoryStore, predicate: &str, times: &[Option<i64>]) -> Vec<String> {
    times
        .iter()
        .map(|&at_ms| {
            let mut states = store
                .scan_state_records(&scope(), state_scan(usize::MAX, at_ms))
                .unwrap()
                .into_iter()
                .filter(|state| state.predicate.as_deref() == Some(predicate))
                .map(|state| {
                    format!(
                        "{:?} {:?} {:?} {:?} {:?}",
                        state.state_kind,
                        state.object_value,
                        state.subject_entity_id,
                        state.members,
                        state.rule_ids
                    )
                })
                .collect::<Vec<_>>();
            states.sort();
            format!("at {at_ms:?}: {states:?}")
        })
        .collect()
}

/// The rule, trigger claim and target slot of the active traces at `at_ms`.
fn traces_at(store: &MemoryStore, at_ms: Option<i64>) -> BTreeSet<(MemoryId, MemoryId, String)> {
    store
        .scan_dependency_traces(&scope(), usize::MAX, at_ms)
        .unwrap()
        .into_iter()
        .map(|trace| {
            (
                trace.rule_id,
                trace.trigger_claim_id,
                format!("{:?}", trace.target_slot_id),
            )
        })
        .collect()
}

const TIMES: [Option<i64>; 5] = [Some(12), Some(17), Some(25), Some(35), None];

/// An owner retraction at `retract_at_ms`, with entity_project named "proj" and the rule on its
/// slots. With `alias_first` the entity has alias "project" before the owner claim is written;
/// otherwise a later entity write adds the alias and moves the claim.
fn store_with_retracted_moved_owner(retract_at_ms: i64, alias_first: bool) -> EvidencedStore {
    let store = EvidencedStore::create(&temp_dir("retracted_moved_owner"), 3).unwrap();
    let aliases: &[&str] = if alias_first { &["project"] } else { &[] };
    store
        .apply_state_mutation_batch(batch(
            100,
            vec![fact("claim_seed", "proj", "budget", "10k", 5)],
            vec![entity("entity_project", "proj", aliases, "claim_seed")],
            vec![derive_rule("proj", "owner", "proj", "reviewer")],
            Vec::new(),
        ))
        .unwrap();
    store
        .append_claim(&fact("claim_owner", "project", "owner", "ana", 10), None)
        .unwrap();
    store
        .add_correction(&claim_correction(
            &scope(),
            CorrectionOperation::Retract,
            "claim_owner",
            retract_at_ms,
        ))
        .unwrap();
    if !alias_first {
        store
            .apply_state_mutation_batch(batch(
                300,
                Vec::new(),
                vec![entity("entity_project", "proj", &["project"], "claim_seed")],
                Vec::new(),
                Vec::new(),
            ))
            .unwrap();
    }
    store
}

#[test]
fn an_entity_move_fires_rules_on_the_corrected_moved_claims() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    for retract_at_ms in [10, 20] {
        let direct = store_with_retracted_moved_owner(retract_at_ms, true);
        let moved = store_with_retracted_moved_owner(retract_at_ms, false);
        assert_eq!(
            states_of(&moved, "owner", &TIMES),
            states_of(&direct, "owner", &TIMES),
            "retracted at {retract_at_ms}"
        );
        // Retracted at its start, the moved owner never derives a reviewer. The direct store
        // derived one before the retraction and keeps it marked unsupported.
        let reviewers = states_of(&moved, "reviewer", &TIMES);
        if retract_at_ms == 10 {
            assert!(
                reviewers.iter().all(|states| states.ends_with(": []")),
                "{reviewers:?}"
            );
        } else {
            assert_eq!(reviewers, states_of(&direct, "reviewer", &TIMES));
        }
    }
}

#[test]
fn an_entity_move_retracts_what_rules_derived_from_a_claim_forgotten_in_its_batch() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let forget = || claim_correction(&scope(), CorrectionOperation::Forget, "claim_owner", 10);
    let owner = || fact("claim_owner", "project", "owner", "ana", 10);
    let project = || entity("entity_project", "project", &[], "claim_owner");
    let rule = || derive_rule("project", "owner", "project", "reviewer");

    let direct = EvidencedStore::create(&temp_dir("forget_moved_direct"), 3).unwrap();
    direct
        .apply_state_mutation_batch(batch(
            100,
            vec![owner()],
            vec![project()],
            vec![rule()],
            Vec::new(),
        ))
        .unwrap();
    direct
        .apply_state_mutation_batch(batch(
            200,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![forget()],
        ))
        .unwrap();

    let moved = EvidencedStore::create(&temp_dir("forget_moved"), 3).unwrap();
    moved
        .apply_state_mutation_batch(batch(
            100,
            vec![owner()],
            Vec::new(),
            vec![rule()],
            Vec::new(),
        ))
        .unwrap();
    moved
        .apply_state_mutation_batch(batch(
            200,
            Vec::new(),
            vec![project()],
            Vec::new(),
            vec![forget()],
        ))
        .unwrap();

    for predicate in ["owner", "reviewer"] {
        assert_eq!(
            states_of(&moved, predicate, &TIMES),
            states_of(&direct, predicate, &TIMES),
            "{predicate}"
        );
    }
}

/// Team "team" with alias "my_team", team "other", the rule, the claims and the corrections. A third entity named "my_team" and "other" makes "my_team"
/// ambiguous: with `split_first` it exists before the claims, otherwise it is added after the
/// corrections.
fn store_with_split_team(
    name: &str,
    rule: RuleInput,
    claims: Vec<ClaimRecord>,
    corrections: Vec<CorrectionRecord>,
    split_first: bool,
) -> EvidencedStore {
    let store = EvidencedStore::create(&temp_dir(name), 3).unwrap();
    store
        .append_claim(&fact("claim_seed", "seed", "note", "x", 1), None)
        .unwrap();
    let split = || entity("entity_my_team", "my_team", &["other"], "claim_seed");
    let mut entities = vec![
        entity("entity_team", "team", &["my_team"], "claim_seed"),
        entity("entity_other", "other", &[], "claim_seed"),
    ];
    if split_first {
        entities.push(split());
    }
    store
        .apply_state_mutation_batch(batch(100, Vec::new(), entities, vec![rule], Vec::new()))
        .unwrap();
    store
        .apply_state_mutation_batch(batch(200, claims, Vec::new(), Vec::new(), Vec::new()))
        .unwrap();
    for correction in corrections {
        store.add_correction(&correction).unwrap();
    }
    if !split_first {
        store
            .apply_state_mutation_batch(batch(
                300,
                Vec::new(),
                vec![split()],
                Vec::new(),
                Vec::new(),
            ))
            .unwrap();
    }
    store
}

fn budget_rule() -> RuleInput {
    derive_rule("project", "budget", "team", "plan")
}

#[test]
fn a_partly_vacated_slot_keeps_the_traces_and_rules_of_the_claims_that_stay() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let claims = || {
        vec![
            fact("claim_budget", "project", "budget", "10k", 10),
            fact("claim_my_team", "my_team", "plan", "override", 20),
        ]
    };
    let direct = store_with_split_team(
        "split_traces_direct",
        budget_rule(),
        claims(),
        Vec::new(),
        true,
    );
    let moved = store_with_split_team("split_traces", budget_rule(), claims(), Vec::new(), false);
    assert_eq!(
        states_of(&moved, "plan", &TIMES),
        states_of(&direct, "plan", &TIMES)
    );
    for at_ms in TIMES {
        assert_eq!(
            traces_at(&moved, at_ms),
            traces_at(&direct, at_ms),
            "at {at_ms:?}"
        );
    }
}

#[test]
fn a_partly_vacated_slot_keeps_the_boundaries_of_the_claims_that_stay() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let tag = |id: &str, value: &str| {
        make_claim(
            &scope(),
            id,
            "team",
            "tags",
            Some(value),
            10,
            (ClaimKind::Relationship, ClaimPolarity::Affirmative),
        )
    };
    let claims = || {
        let mut ending = tag("claim_stay_1", "a");
        ending.valid_to_ms = Some(20);
        vec![
            ending,
            tag("claim_stay_2", "b"),
            fact("claim_my_team", "my_team", "tags", "x", 15),
        ]
    };
    let retract = || {
        vec![claim_correction(
            &scope(),
            CorrectionOperation::Retract,
            "claim_my_team",
            15,
        )]
    };
    let store = |name: &str, split_first: bool| {
        store_with_split_team(name, budget_rule(), claims(), retract(), split_first)
    };
    let direct = store("split_boundaries_direct", true);
    let moved = store("split_boundaries", false);
    assert!(states_of(&direct, "tags", &[Some(25)])[0].contains(r#"[\"b\"]"#));
    assert_eq!(
        states_of(&moved, "tags", &TIMES),
        states_of(&direct, "tags", &TIMES)
    );
}

fn city(id: &str, subject: &str, value: &str, at_ms: i64) -> ClaimRecord {
    fact(id, subject, "city", value, at_ms)
}

fn home_city_alias() -> SlotAliasInput {
    SlotAliasInput {
        id: Some("slot_alias_home_city".to_string()),
        scope: scope(),
        visibility: Visibility::Private,
        policy_tags: Vec::new(),
        alias_subject: "home".to_string(),
        alias_predicate: "city".to_string(),
        canonical_slot_id: None,
        target_claim_id: Some("claim_house".to_string()),
        source_claim_ids: vec!["claim_house".to_string()],
        valid_from_ms: None,
        valid_to_ms: None,
    }
}

#[test]
fn a_slot_alias_keeps_the_slot_corrections_of_the_aliased_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let direct = EvidencedStore::create(&temp_dir("alias_slot_correction_direct"), 3).unwrap();
    direct
        .append_claim(&city("claim_house", "household", "Denver", 10), None)
        .unwrap();
    direct.add_slot_alias(home_city_alias(), 50).unwrap();
    direct
        .append_claim(&city("claim_home", "home", "Lima", 20), None)
        .unwrap();
    direct
        .add_correction(&slot_retraction("home", "city", 30))
        .unwrap();

    let aliased = EvidencedStore::create(&temp_dir("alias_slot_correction"), 3).unwrap();
    aliased
        .append_claim(&city("claim_house", "household", "Denver", 10), None)
        .unwrap();
    aliased
        .append_claim(&city("claim_home", "home", "Lima", 20), None)
        .unwrap();
    aliased
        .add_correction(&slot_retraction("home", "city", 30))
        .unwrap();
    aliased.add_slot_alias(home_city_alias(), 100).unwrap();

    let times = [Some(15), Some(25), Some(35), None];
    assert_eq!(
        states_of(&aliased, "city", &times),
        states_of(&direct, "city", &times)
    );
}

#[test]
fn an_entity_move_keeps_the_slot_corrections_of_the_vacated_slot() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let owner = || fact("claim_owner", "project", "owner", "ana", 10);
    let project = || entity("entity_project", "project", &[], "claim_owner");
    let direct = EvidencedStore::create(&temp_dir("move_slot_correction_direct"), 3).unwrap();
    direct
        .apply_state_mutation_batch(batch(
            100,
            vec![owner()],
            vec![project()],
            Vec::new(),
            Vec::new(),
        ))
        .unwrap();
    direct
        .add_correction(&slot_retraction("project", "owner", 20))
        .unwrap();
    let expected = states_of(&direct, "owner", &TIMES);
    for through_batch in [false, true] {
        let moved = EvidencedStore::create(&temp_dir("move_slot_correction"), 3).unwrap();
        moved.append_claim(&owner(), None).unwrap();
        moved
            .add_correction(&slot_retraction("project", "owner", 20))
            .unwrap();
        if through_batch {
            moved
                .apply_state_mutation_batch(batch(
                    200,
                    Vec::new(),
                    vec![project()],
                    Vec::new(),
                    Vec::new(),
                ))
                .unwrap();
        } else {
            moved.add_entity(project(), None).unwrap();
        }
        assert_eq!(
            states_of(&moved, "owner", &TIMES),
            expected,
            "through batch: {through_batch}"
        );
    }
}

#[test]
fn a_rebuild_keeps_the_stored_embedding_of_a_derived_claim() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let write = |store: &EvidencedStore, embeddings: BTreeMap<MemoryId, Vec<f32>>| {
        store
            .apply_state_mutation_batch_with_claim_embeddings(
                batch(
                    100,
                    vec![fact("claim_owner", "project", "owner", "ana", 10)],
                    Vec::new(),
                    vec![derive_rule("project", "owner", "project", "reviewer")],
                    Vec::new(),
                ),
                embeddings,
            )
            .unwrap()
    };
    let probe = EvidencedStore::create(&temp_dir("derived_embedding_probe"), 3).unwrap();
    let derived_id = write(&probe, BTreeMap::new()).derived_claims[0].id.clone();

    let store = EvidencedStore::create(&temp_dir("derived_embedding"), 3).unwrap();
    let embedding = vec![0.25f32, 0.5, 0.75];
    write(
        &store,
        BTreeMap::from([(derived_id.clone(), embedding.clone())]),
    );
    let stored_embedding = || {
        store.claims.fetch(vec![derived_id.clone()]).unwrap()[&derived_id]
            .get_vec_f32("embedding")
            .map(<[f32]>::to_vec)
    };
    assert_eq!(stored_embedding(), Some(embedding.clone()));
    store.refresh_state_projection(&scope(), None).unwrap();
    assert_eq!(stored_embedding(), Some(embedding));
}

#[test]
fn a_correction_keeps_the_stored_embedding_of_a_derived_claim_it_derives_again() {
    // The retraction of the later owner "bea" at 15 fires the rule on "ana", who holds then.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let write = |store: &EvidencedStore, embeddings: BTreeMap<MemoryId, Vec<f32>>| {
        store
            .apply_state_mutation_batch_with_claim_embeddings(
                batch(
                    100,
                    vec![fact("claim_owner", "project", "owner", "ana", 10)],
                    Vec::new(),
                    vec![derive_rule("project", "owner", "project", "reviewer")],
                    Vec::new(),
                ),
                embeddings,
            )
            .unwrap()
    };
    let probe = EvidencedStore::create(&temp_dir("corrected_embedding_probe"), 3).unwrap();
    let derived_id = write(&probe, BTreeMap::new()).derived_claims[0].id.clone();

    let store = EvidencedStore::create(&temp_dir("corrected_embedding"), 3).unwrap();
    let embedding = vec![0.25f32, 0.5, 0.75];
    write(
        &store,
        BTreeMap::from([(derived_id.clone(), embedding.clone())]),
    );
    store
        .append_claim(
            &fact("claim_owner_bea", "project", "owner", "bea", 20),
            None,
        )
        .unwrap();
    store
        .add_correction(&claim_correction(
            &scope(),
            CorrectionOperation::Retract,
            "claim_owner_bea",
            15,
        ))
        .unwrap();
    let stored = store.claims.fetch(vec![derived_id.clone()]).unwrap();
    assert_eq!(
        stored[&derived_id]
            .get_vec_f32("embedding")
            .map(<[f32]>::to_vec),
        Some(embedding)
    );
}

#[test]
fn a_rebuild_ends_the_open_state_of_a_rule_slot_that_lost_its_claims() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = EvidencedStore::create(&temp_dir("rebuild_empty_rule_slot"), 3).unwrap();
    store
        .apply_state_mutation_batch(batch(
            100,
            vec![fact("claim_owner", "project", "owner", "ana", 10)],
            Vec::new(),
            vec![derive_rule("project", "owner", "project", "reviewer")],
            Vec::new(),
        ))
        .unwrap();
    let derived_ids = store
        .scan_claims(&scope(), usize::MAX, None)
        .unwrap()
        .into_iter()
        .map(|claim| claim.id)
        .collect::<Vec<_>>();
    for id in derived_ids {
        store.claims.delete(&format!("id = '{id}'")).unwrap();
    }
    store.refresh_state_projection(&scope(), None).unwrap();
    for predicate in ["owner", "reviewer"] {
        assert_eq!(
            states_of(&store, predicate, &[Some(15), None]),
            ["at Some(15): []", "at None: []"],
            "{predicate}"
        );
    }
}

#[test]
fn a_partly_vacated_slot_keeps_the_trace_of_a_rule_that_a_replaced_trigger_fires() {
    // The on-change rule fires on the value that replaces "10k" at 15, which is not stored.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let mut rule = budget_rule();
    rule.activation = RuleActivation::OnChange;
    let claims = || {
        vec![
            fact("claim_budget", "project", "budget", "10k", 10),
            fact("claim_my_team", "my_team", "plan", "override", 20),
        ]
    };
    let replace = || {
        let mut correction =
            claim_correction(&scope(), CorrectionOperation::Replace, "claim_budget", 15);
        correction.new_value = Some("20k".to_string());
        vec![correction]
    };
    let store = |name: &str, split_first: bool| {
        store_with_split_team(name, rule.clone(), claims(), replace(), split_first)
    };
    let direct = store("split_replaced_trigger_direct", true);
    let moved = store("split_replaced_trigger", false);
    assert!(states_of(&direct, "plan", &[Some(17)])[0].contains("20k"));
    assert_eq!(
        states_of(&moved, "plan", &TIMES),
        states_of(&direct, "plan", &TIMES)
    );
    for at_ms in TIMES {
        assert_eq!(
            traces_at(&moved, at_ms),
            traces_at(&direct, at_ms),
            "at {at_ms:?}"
        );
    }
}

#[test]
fn a_partly_vacated_slot_keeps_the_correction_boundaries_of_the_claims_that_stay() {
    // The forget of "a" at 20 starts no state while the fact tombstone from 12 hides the set.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let tag = |id: &str, value: &str| {
        make_claim(
            &scope(),
            id,
            "team",
            "tags",
            Some(value),
            10,
            (ClaimKind::Relationship, ClaimPolarity::Affirmative),
        )
    };
    let claims = || {
        vec![
            tag("claim_stay_1", "a"),
            tag("claim_stay_2", "b"),
            fact("claim_my_team", "my_team", "tags", "x", 12),
        ]
    };
    let corrections = || {
        vec![
            claim_correction(&scope(), CorrectionOperation::Retract, "claim_my_team", 12),
            claim_correction(&scope(), CorrectionOperation::Forget, "claim_stay_1", 20),
        ]
    };
    let store = |name: &str, split_first: bool| {
        store_with_split_team(name, budget_rule(), claims(), corrections(), split_first)
    };
    let direct = store("split_correction_boundaries_direct", true);
    let moved = store("split_correction_boundaries", false);
    let times = [Some(11), Some(15), Some(25), None];
    assert!(states_of(&direct, "tags", &[Some(25)])[0].contains(r#"[\"b\"]"#));
    assert_eq!(
        states_of(&moved, "tags", &times),
        states_of(&direct, "tags", &times)
    );
}

#[test]
fn a_moved_claim_that_ends_fires_its_rules_at_its_end() {
    // The owner "ana" holds from 10 to 20 unless a retraction ends her at 12. When she ends after
    // the reviewer "carol" starts at 15, the reviewer rule marks "carol" unsupported.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = |retracted: bool, alias_first: bool| {
        let store = EvidencedStore::create(&temp_dir("moved_claim_end"), 3).unwrap();
        let aliases: &[&str] = if alias_first { &["project"] } else { &[] };
        store
            .apply_state_mutation_batch(batch(
                100,
                vec![
                    fact("claim_seed", "proj", "budget", "10k", 5),
                    fact("claim_reviewer", "proj", "reviewer", "carol", 15),
                ],
                vec![entity("entity_project", "proj", aliases, "claim_seed")],
                vec![derive_rule("proj", "owner", "proj", "reviewer")],
                Vec::new(),
            ))
            .unwrap();
        let mut owner = fact("claim_owner", "project", "owner", "ana", 10);
        owner.valid_to_ms = Some(20);
        let corrections = if retracted {
            vec![claim_correction(
                &scope(),
                CorrectionOperation::Retract,
                "claim_owner",
                12,
            )]
        } else {
            Vec::new()
        };
        store
            .apply_state_mutation_batch(batch(
                200,
                vec![owner],
                Vec::new(),
                Vec::new(),
                corrections,
            ))
            .unwrap();
        if !alias_first {
            store
                .apply_state_mutation_batch(batch(
                    300,
                    Vec::new(),
                    vec![entity("entity_project", "proj", &["project"], "claim_seed")],
                    Vec::new(),
                    Vec::new(),
                ))
                .unwrap();
        }
        store
    };
    let direct = store(false, true);
    let moved = store(false, false);
    assert!(states_of(&direct, "reviewer", &[Some(25)])[0].contains("Unsupported"));
    for predicate in ["owner", "reviewer"] {
        assert_eq!(
            states_of(&moved, predicate, &TIMES),
            states_of(&direct, predicate, &TIMES),
            "{predicate}"
        );
    }
    let retracted = store(true, false);
    let reviewers = states_of(&retracted, "reviewer", &[Some(25), None]);
    assert!(
        reviewers.iter().all(|states| states.contains("carol")),
        "{reviewers:?}"
    );
}

#[test]
fn an_entity_move_projects_a_moved_slot_correction_from_before_the_moved_claim() {
    // The retraction of "project"'s owner at 15 ends "bob" of "proj" once "project" names it.
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let store = |alias_first: bool, through_batch: bool| {
        let store = EvidencedStore::create(&temp_dir("moved_early_correction"), 3).unwrap();
        let aliases: &[&str] = if alias_first { &["project"] } else { &[] };
        store
            .apply_state_mutation_batch(batch(
                100,
                vec![fact("claim_proj_owner", "proj", "owner", "bob", 5)],
                vec![entity(
                    "entity_project",
                    "proj",
                    aliases,
                    "claim_proj_owner",
                )],
                Vec::new(),
                Vec::new(),
            ))
            .unwrap();
        store
            .append_claim(&fact("claim_owner", "project", "owner", "ana", 20), None)
            .unwrap();
        store
            .add_correction(&slot_retraction("project", "owner", 15))
            .unwrap();
        if !alias_first {
            let project = entity("entity_project", "proj", &["project"], "claim_proj_owner");
            if through_batch {
                store
                    .apply_state_mutation_batch(batch(
                        300,
                        Vec::new(),
                        vec![project],
                        Vec::new(),
                        Vec::new(),
                    ))
                    .unwrap();
            } else {
                store.add_entity(project, None).unwrap();
            }
        }
        store
    };
    let times = [Some(7), Some(17), Some(25), None];
    let expected = states_of(&store(true, false), "owner", &times);
    assert!(expected[1].contains("Tombstone"), "{expected:?}");
    for through_batch in [false, true] {
        assert_eq!(
            states_of(&store(false, through_batch), "owner", &times),
            expected,
            "through batch: {through_batch}"
        );
    }
}
