use super::*;
use crate::types::{
    EntityTypeDef, Ontology, OntologyValueType, PredicateDef, StructuralRuleDef,
    ONTOLOGY_OPEN_POLICY_TAG, ONTOLOGY_STRUCTURAL_POLICY_TAG, ONTOLOGY_UNBOUND_POLICY_TAG,
};

fn seed_entity(
    store: &MemoryStore,
    scope: &MemoryScope,
    id: &str,
    entity_type: &str,
    canonical_name: &str,
    aliases: &[&str],
) {
    store
        .add_entity(
            EntityInput {
                id: Some(id.to_string()),
                scope: scope.clone(),
                visibility: Visibility::Private,
                policy_tags: Vec::new(),
                entity_type: entity_type.to_string(),
                canonical_name: canonical_name.to_string(),
                aliases: aliases.iter().map(|alias| (*alias).to_string()).collect(),
                source_claim_ids: Vec::new(),
                merge_parent_ids: Vec::new(),
                split_from_id: None,
                confidence: Some(1.0),
            },
            None,
        )
        .unwrap();
}

#[test]
fn ontology_round_trips_across_reopen() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_round_trip");
    let scope = scope();
    {
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        assert!(store.ontology(&scope).unwrap().is_none());
        store.install_ontology(&scope, &Ontology::core()).unwrap();
        assert_eq!(store.ontology(&scope).unwrap(), Some(Ontology::core()));
    }
    let reopened = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
    assert_eq!(reopened.ontology(&scope).unwrap(), Some(Ontology::core()));

    let extended = reopened
        .extend_ontology(
            &scope,
            vec![
                EntityTypeDef {
                    name: "vendor".to_string(),
                    predicates: vec![PredicateDef::new(
                        "sla",
                        OntologyValueType::Scalar,
                        &["service_level"],
                    )],
                },
                EntityTypeDef {
                    name: "incident".to_string(),
                    predicates: vec![PredicateDef::new("severity", OntologyValueType::Enum, &[])],
                },
            ],
            vec![StructuralRuleDef {
                trigger_type: "vendor".to_string(),
                trigger_predicate: "sla".to_string(),
                target_type: "incident".to_string(),
                target_predicate: "severity".to_string(),
                via_predicate: "vendor".to_string(),
                action: RuleAction::MarkUnsupported,
                value_template: None,
            }],
        )
        .unwrap();
    assert_eq!(extended.entity_types.len(), 6);
    assert_eq!(extended.structural_rules.len(), 3);
    assert_eq!(
        extended.entity_type("vendor").unwrap().predicates.len(),
        Ontology::core()
            .entity_type("vendor")
            .unwrap()
            .predicates
            .len()
            + 1
    );
    assert_eq!(reopened.ontology(&scope).unwrap(), Some(extended));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resolve_predicate_maps_names_and_aliases() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_resolve_predicate");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    store.install_ontology(&scope, &Ontology::core()).unwrap();

    assert_eq!(
        store
            .resolve_predicate(&scope, "person", "manager")
            .unwrap(),
        Some(("manager".to_string(), OntologyValueType::Scalar))
    );
    assert_eq!(
        store
            .resolve_predicate(&scope, "person", "  Reports To ")
            .unwrap(),
        Some(("manager".to_string(), OntologyValueType::Scalar))
    );
    assert_eq!(
        store.resolve_predicate(&scope, "vendor", "cost").unwrap(),
        Some(("price".to_string(), OntologyValueType::Money))
    );
    assert_eq!(
        store
            .resolve_predicate(&scope, "person", "favourite tea")
            .unwrap(),
        None
    );
    assert_eq!(
        store
            .resolve_predicate(&scope, "spaceship", "warp")
            .unwrap(),
        None
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn open_predicate_promotes_on_third_sighting() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_open_predicate");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    store.install_ontology(&scope, &Ontology::core()).unwrap();

    assert!(!store
        .note_open_predicate(&scope, "person", "Desk Number")
        .unwrap());
    assert!(!store
        .note_open_predicate(&scope, "person", "desk number")
        .unwrap());
    assert!(store
        .note_open_predicate(&scope, "person", "desk  number")
        .unwrap());
    assert_eq!(
        store
            .resolve_predicate(&scope, "person", "Desk Number")
            .unwrap(),
        Some(("desk number".to_string(), OntologyValueType::Scalar))
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn claim_predicates_are_canonicalized_and_open_predicates_tagged() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_claim_predicate");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    store.install_ontology(&scope, &Ontology::core()).unwrap();
    seed_entity(&store, &scope, "entity_sarah", "person", "Sarah Kim", &[]);

    let aliased = make_claim(
        &scope,
        "claim_sarah_reports_to",
        "Sarah Kim",
        "reports_to",
        Some("Dana"),
        10,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    store.append_claim(&aliased, None).unwrap();
    let unknown = make_claim(
        &scope,
        "claim_sarah_desk",
        "Sarah Kim",
        "desk number",
        Some("4B"),
        11,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    store.append_claim(&unknown, None).unwrap();

    let stored = store
        .scan_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .map(|claim| (claim.id.clone(), claim))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(
        stored["claim_sarah_reports_to"].predicate.as_deref(),
        Some("manager")
    );
    assert!(!stored["claim_sarah_reports_to"]
        .policy_tags
        .iter()
        .any(|tag| tag == ONTOLOGY_OPEN_POLICY_TAG));
    assert_eq!(
        stored["claim_sarah_desk"].predicate.as_deref(),
        Some("desk number")
    );
    assert!(stored["claim_sarah_desk"]
        .policy_tags
        .iter()
        .any(|tag| tag == ONTOLOGY_OPEN_POLICY_TAG));

    let mut rule = make_derived_rule_inputs();
    rule.id = Some("rule_alias_endpoint".to_string());
    rule.trigger_subject_key = "Sarah Kim".to_string();
    rule.trigger_predicate_key = "boss".to_string();
    rule.target_subject_key = "Sarah Kim".to_string();
    rule.target_predicate_key = "title".to_string();
    rule.trigger_subject = Some("Sarah Kim".to_string());
    rule.trigger_predicate = Some("boss".to_string());
    rule.target_subject = Some("Sarah Kim".to_string());
    rule.target_predicate = Some("title".to_string());
    rule.activation = RuleActivation::OnChange;
    rule.action = RuleAction::MarkUnsupported;
    rule.value_template = None;
    let record = store.add_rule(rule).unwrap();
    assert_eq!(record.trigger_predicate_key, "manager");
    assert_eq!(record.target_predicate_key, "role");

    let _ = std::fs::remove_dir_all(&dir);
}

fn install_vendor_quote_fixture(store: &MemoryStore, scope: &MemoryScope) {
    store.install_ontology(scope, &Ontology::core()).unwrap();
    seed_entity(store, scope, "entity_acme", "vendor", "Acme Cloud", &[]);
    seed_entity(store, scope, "entity_quote", "quote", "Q3-quote", &[]);
    for claim in [
        make_claim(
            scope,
            "claim_quote_vendor",
            "Q3-quote",
            "vendor",
            Some("Acme Cloud"),
            1,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        ),
        make_claim(
            scope,
            "claim_quote_amount",
            "Q3-quote",
            "amount",
            Some("$12,000"),
            2,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        ),
        make_claim(
            scope,
            "claim_vendor_price_prior",
            "Acme Cloud",
            "price",
            Some("$1.00 per unit"),
            3,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        ),
    ] {
        store.append_claim(&claim, None).unwrap();
    }
}

fn run_vendor_price_change(dir_name: &str) -> (Vec<String>, Vec<String>) {
    let dir = temp_dir(dir_name);
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    install_vendor_quote_fixture(&store, &scope);

    let changed = make_claim(
        &scope,
        "claim_vendor_price_new",
        "Acme Cloud",
        "price",
        Some("$1.40 per unit"),
        10,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    store.append_claim(&changed, None).unwrap();

    let structural_rule_ids = store
        .scan_rules(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .filter(|rule| {
            rule.policy_tags
                .iter()
                .any(|tag| tag == ONTOLOGY_STRUCTURAL_POLICY_TAG)
        })
        .map(|rule| rule.id)
        .collect::<Vec<_>>();
    let traces = store
        .scan_dependency_traces(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .map(|trace| format!("{}|{:?}", trace.rule_id, trace.target_slot_id))
        .collect::<Vec<_>>();

    let amount_slot = store
        .scan_slots(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate_key == "amount")
        .expect("quote amount slot");
    let unsupported = store
        .scan_state_records(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .any(|state| {
            state.slot_id.as_deref() == Some(amount_slot.slot_key.as_str())
                && matches!(state.state_kind, StateRecordKind::Unsupported)
        });
    assert!(unsupported, "quote.amount should project as unsupported");

    let _ = std::fs::remove_dir_all(&dir);
    (structural_rule_ids, traces)
}

#[test]
fn structural_rule_marks_dependent_quote_amount_unsupported() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let (rule_ids, traces) = run_vendor_price_change("ontology_structural_vendor");
    assert_eq!(rule_ids.len(), 1);
    assert!(rule_ids[0].starts_with("rule_struct_"));
    assert!(!traces.is_empty());
}

#[test]
fn structural_rule_materialization_is_deterministic() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let first = run_vendor_price_change("ontology_structural_repeat_a");
    let second = run_vendor_price_change("ontology_structural_repeat_b");
    assert_eq!(first, second);
}

#[test]
fn structural_rule_fires_through_set_valued_via_predicate() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_structural_members");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    store.install_ontology(&scope, &Ontology::core()).unwrap();
    seed_entity(&store, &scope, "entity_sarah", "person", "Sarah Kim", &[]);
    seed_entity(&store, &scope, "entity_atlas", "project", "Atlas", &[]);

    for claim in [
        make_claim(
            &scope,
            "claim_atlas_member_sarah",
            "Atlas",
            "members",
            Some("Sarah Kim"),
            1,
            ClaimKind::Relationship,
            ClaimPolarity::Affirmative,
        ),
        make_claim(
            &scope,
            "claim_atlas_member_lee",
            "Atlas",
            "members",
            Some("Lee"),
            2,
            ClaimKind::Relationship,
            ClaimPolarity::Affirmative,
        ),
        make_claim(
            &scope,
            "claim_sarah_team_prior",
            "Sarah Kim",
            "team",
            Some("Platform"),
            3,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        ),
    ] {
        store.append_claim(&claim, None).unwrap();
    }

    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_sarah_team_new",
                "Sarah Kim",
                "team",
                Some("Infrastructure"),
                10,
                ClaimKind::Fact,
                ClaimPolarity::Affirmative,
            ),
            None,
        )
        .unwrap();

    let structural = store
        .scan_rules(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .filter(|rule| {
            rule.policy_tags
                .iter()
                .any(|tag| tag == ONTOLOGY_STRUCTURAL_POLICY_TAG)
        })
        .collect::<Vec<_>>();
    assert_eq!(structural.len(), 1);
    assert_eq!(structural[0].target_predicate_key, "members");

    let members_slot = structural[0]
        .target_slot_id
        .clone()
        .expect("bound structural target");
    let unsupported = store
        .scan_state_records(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .any(|state| {
            state.slot_id.as_deref() == Some(members_slot.as_str())
                && matches!(state.state_kind, StateRecordKind::Unsupported)
        });
    assert!(unsupported, "project.members should project as unsupported");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn empty_ontology_leaves_existing_propagation_unchanged() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();

    let run = |name: &str, ontology: Option<Ontology>| {
        let dir = temp_dir(name);
        let scope = scope();
        let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
        if let Some(ontology) = ontology {
            store.install_ontology(&scope, &ontology).unwrap();
        }
        let mut unsupported_rule = make_derived_rule_inputs();
        unsupported_rule.id = Some("rule_unsupported".to_string());
        unsupported_rule.trigger_subject_key = "account".to_string();
        unsupported_rule.trigger_predicate_key = "payment_vendor".to_string();
        unsupported_rule.target_subject_key = "account".to_string();
        unsupported_rule.target_predicate_key = "billing_contact".to_string();
        unsupported_rule.target_subject = Some("account".to_string());
        unsupported_rule.target_predicate = Some("billing_contact".to_string());
        unsupported_rule.activation = RuleActivation::OnChange;
        unsupported_rule.action = RuleAction::MarkUnsupported;
        unsupported_rule.value_template = None;
        unsupported_rule.value = None;
        store
            .append_claim(
                &make_claim(
                    &scope,
                    "claim_vendor_prior",
                    "account",
                    "payment_vendor",
                    Some("legacy"),
                    1,
                    ClaimKind::Fact,
                    ClaimPolarity::Affirmative,
                ),
                None,
            )
            .unwrap();
        store.add_rule(unsupported_rule).unwrap();

        let target = make_claim(
            &scope,
            "claim_billing",
            "account",
            "billing_contact",
            Some("morgan"),
            5,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let trigger = make_claim(
            &scope,
            "claim_vendor",
            "account",
            "payment_vendor",
            Some("northstar"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        );
        let applications = store
            .resolve_rules_for_changed_claims(
                "case-unsupported",
                &[target, trigger],
                &HashSet::from(["claim_billing".to_string(), "claim_vendor".to_string()]),
                3,
            )
            .unwrap();
        let summary = applications
            .into_iter()
            .map(|application| {
                (
                    application.rule_id,
                    application.trace_id,
                    application.claim.id,
                    application.claim.predicate,
                    application.claim.claim_text,
                )
            })
            .collect::<Vec<_>>();
        let _ = std::fs::remove_dir_all(&dir);
        summary
    };

    let without = run("ontology_guard_none", None);
    let with_empty = run("ontology_guard_empty", Some(Ontology::default()));
    assert_eq!(without.len(), 1);
    assert_eq!(without, with_empty);
}

#[test]
fn ontology_json_api_round_trips() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_json_api");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let scope_json = serde_json::to_string(&scope).unwrap();

    assert_eq!(store.ontology_json(&scope_json).unwrap(), "null");
    let core_json = MemoryStore::core_ontology_json().unwrap();
    store
        .install_ontology_json(&scope_json, &core_json)
        .unwrap();
    let read_back = store.ontology_json(&scope_json).unwrap();
    assert_eq!(
        serde_json::from_str::<Option<Ontology>>(&read_back).unwrap(),
        Some(Ontology::core())
    );
    assert_eq!(
        store
            .resolve_predicate_json(&scope_json, "vendor", "rate")
            .unwrap(),
        "[\"price\",\"money\"]"
    );
    let extended = store
        .extend_ontology_json(
            &scope_json,
            "[{\"name\":\"incident\",\"predicates\":[{\"name\":\"severity\"}]}]",
            "[]",
        )
        .unwrap();
    let extended = serde_json::from_str::<Ontology>(&extended).unwrap();
    assert!(extended.entity_type("incident").is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

/// A rule whose trigger predicate the schema does not know, on a typed subject with a schema
/// target. Returns the stored rule and whether the target slot projected as unsupported.
fn run_off_schema_rule(dir_name: &str, install_ontology: bool) -> (RuleRecord, bool) {
    let dir = temp_dir(dir_name);
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    if install_ontology {
        store.install_ontology(&scope, &Ontology::core()).unwrap();
    }
    seed_entity(&store, &scope, "entity_sarah", "person", "Sarah Kim", &[]);
    for claim in [
        make_claim(
            &scope,
            "claim_sarah_badge",
            "Sarah Kim",
            "badge colour",
            Some("blue"),
            10,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        ),
        make_claim(
            &scope,
            "claim_sarah_role",
            "Sarah Kim",
            "role",
            Some("warehouse lead"),
            11,
            ClaimKind::Fact,
            ClaimPolarity::Affirmative,
        ),
    ] {
        store.append_claim(&claim, None).unwrap();
    }

    let mut input = make_derived_rule_inputs();
    input.id = Some("rule_badge_role".to_string());
    input.trigger_subject_key = "Sarah Kim".to_string();
    input.trigger_predicate_key = "badge colour".to_string();
    input.target_subject_key = "Sarah Kim".to_string();
    input.target_predicate_key = "role".to_string();
    input.trigger_subject = Some("Sarah Kim".to_string());
    input.trigger_predicate = Some("badge colour".to_string());
    input.target_subject = Some("Sarah Kim".to_string());
    input.target_predicate = Some("role".to_string());
    input.activation = RuleActivation::OnChange;
    input.action = RuleAction::MarkUnsupported;
    input.value_template = None;
    let rule = store.add_rule(input).unwrap();

    let changed = make_claim(
        &scope,
        "claim_sarah_badge_new",
        "Sarah Kim",
        "badge colour",
        Some("green"),
        20,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    store.append_claim(&changed, None).unwrap();

    let role_slot = store
        .scan_slots(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|slot| slot.predicate_key == "role")
        .expect("person role slot");
    let unsupported = store
        .scan_state_records(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .any(|state| {
            state.slot_id.as_deref() == Some(role_slot.slot_key.as_str())
                && matches!(state.state_kind, StateRecordKind::Unsupported)
        });

    let _ = std::fs::remove_dir_all(&dir);
    (rule, unsupported)
}

#[test]
fn off_schema_rule_endpoint_is_invalid_and_never_fires() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let (rule, unsupported) = run_off_schema_rule("ontology_rule_admission_typed", true);
    assert!(matches!(
        rule.trigger_binding_status,
        RuleBindingStatus::Invalid
    ));
    assert!(rule
        .policy_tags
        .iter()
        .any(|tag| tag == ONTOLOGY_UNBOUND_POLICY_TAG));
    assert!(!unsupported, "an invalid endpoint must not propagate");
}

#[test]
fn the_same_rule_without_an_ontology_binds_and_fires() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let (rule, unsupported) = run_off_schema_rule("ontology_rule_admission_untyped", false);
    assert!(matches!(
        rule.trigger_binding_status,
        RuleBindingStatus::Bound
    ));
    assert!(!rule
        .policy_tags
        .iter()
        .any(|tag| tag == ONTOLOGY_UNBOUND_POLICY_TAG));
    assert!(unsupported, "an untyped store keeps today's propagation");
}

#[test]
fn an_aliased_predicate_lands_on_the_same_slot_across_batches() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("ontology_batch_alias_slot");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    store.install_ontology(&scope, &Ontology::core()).unwrap();

    let mut canonical = make_claim(
        &scope,
        "claim_ada_role",
        "Ada Lovelace",
        "role",
        Some("engineer"),
        10,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    canonical.subject_entity_type = Some("person".to_string());
    store
        .apply_state_mutation_batch(mutation_batch(&scope, 10, vec![canonical]))
        .unwrap();
    let slot_id = store
        .scan_claims(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|claim| claim.id == "claim_ada_role")
        .and_then(|claim| claim.slot_id)
        .expect("the first claim bound a slot");

    // The second batch names the same attribute by its schema alias and proposes the slot the
    // first batch created. The ontology rewrite has to run before slot admission, or the raw
    // `title` surface is recorded as a slot alias and the two batches disagree on identity.
    let mut aliased = make_claim(
        &scope,
        "claim_ada_title",
        "Ada Lovelace",
        "title",
        Some("principal engineer"),
        20,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    aliased.subject_entity_type = Some("person".to_string());
    aliased.slot_id = Some(slot_id.clone());
    store
        .apply_state_mutation_batch(mutation_batch(&scope, 20, vec![aliased]))
        .unwrap();

    let claims = store.scan_claims(&scope, usize::MAX, None).unwrap();
    let second = claims
        .iter()
        .find(|claim| claim.id == "claim_ada_title")
        .expect("the aliased claim was stored");
    assert_eq!(second.predicate.as_deref(), Some("role"));
    assert_eq!(second.slot_id.as_ref(), Some(&slot_id));
    assert_eq!(second.slot_facet, None);
    assert!(
        store
            .scan_slot_aliases(&scope, usize::MAX, None)
            .unwrap()
            .is_empty(),
        "the raw alias surface was recorded as a slot alias"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn mutation_batch(
    scope: &MemoryScope,
    transaction_time_ms: i64,
    claims: Vec<ClaimRecord>,
) -> StateMutationBatch {
    StateMutationBatch {
        scope: scope.clone(),
        transaction_time_ms,
        propagation_seed: format!("ontology_batch_{transaction_time_ms}"),
        max_rule_hops: 8,
        claims,
        entities: Vec::new(),
        rules: Vec::new(),
        slot_aliases: Vec::new(),
        corrections: Vec::new(),
    }
}
