use super::*;
use crate::types::{DirectoryEntityInput, EntityOrigin, EntityResolution, SeedReport};

fn directory_input(
    external_id: &str,
    canonical_name: &str,
    aliases: &[&str],
) -> DirectoryEntityInput {
    DirectoryEntityInput {
        external_source: "hr".to_string(),
        external_id: external_id.to_string(),
        entity_type: "person".to_string(),
        canonical_name: canonical_name.to_string(),
        aliases: aliases.iter().map(|alias| (*alias).to_string()).collect(),
        policy_tags: Vec::new(),
    }
}

fn alias_keys_for_entity(store: &MemoryStore, scope: &MemoryScope, entity_id: &str) -> Vec<String> {
    let mut keys = store
        .scan_entities(scope, usize::MAX)
        .unwrap()
        .into_iter()
        .find(|entity| entity.id == entity_id)
        .map(|entity| {
            std::iter::once(entity.canonical_name.clone())
                .chain(entity.aliases.clone())
                .map(|name| canonical_slot_part(&name))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    keys.sort();
    keys.dedup();
    keys
}

fn fetch_entity(store: &MemoryStore, entity_id: &str) -> EntityRecord {
    let docs = store.entities.fetch(vec![entity_id.to_string()]).unwrap();
    entity_from_doc(docs.get(entity_id).unwrap()).unwrap()
}

#[test]
fn seeding_a_directory_twice_updates_one_confirmed_entity() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_seed");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let first = store
        .seed_entities(&scope, vec![directory_input("1", "Sarah Kim", &["skim"])])
        .unwrap();
    assert_eq!(first.entities.len(), 1);
    assert!(first.alias_collisions.is_empty());
    let entity_id = first.entities[0].id.clone();
    assert!(entity_id.starts_with("ent_dir_"));

    let second = store
        .seed_entities(
            &scope,
            vec![directory_input("1", "Sarah Kim", &["sarah k"])],
        )
        .unwrap();
    assert_eq!(second.entities.len(), 1);
    assert_eq!(second.entities[0].id, entity_id);
    assert_eq!(
        second.entities[0].aliases,
        vec!["sarah k".to_string(), "skim".to_string()]
    );
    assert!(second.entities[0].confirmed);
    assert_eq!(second.entities[0].origin, EntityOrigin::Directory);
    assert_eq!(second.entities[0].external_source, Some("hr".to_string()));

    assert_eq!(store.scan_entities(&scope, usize::MAX).unwrap().len(), 1);
    assert_eq!(
        alias_keys_for_entity(&store, &scope, &entity_id),
        vec![
            "sarah k".to_string(),
            "sarah kim".to_string(),
            "skim".to_string()
        ]
    );
    let aliases = store
        .entity_aliases_for_keys(
            &scope,
            &[
                "sarah kim".to_string(),
                "skim".to_string(),
                "sarah k".to_string(),
            ],
        )
        .unwrap();
    assert_eq!(aliases.len(), 3);
    assert!(aliases.iter().all(|alias| alias.entity_id == entity_id));

    assert!(matches!(
        store
            .resolve_entity_surface(&scope, "skim", None, &[], Some(10))
            .unwrap(),
        EntityResolution::Confirmed(entity) if entity.id == entity_id
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_surface_two_confirmed_entities_share_is_ambiguous() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_ambiguous");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let report = store
        .seed_entities(
            &scope,
            vec![
                directory_input("1", "Dan Ortiz", &["dan"]),
                directory_input("2", "Dana Cruz", &["dan"]),
            ],
        )
        .unwrap();
    let mut expected = report
        .entities
        .iter()
        .map(|entity| entity.id.clone())
        .collect::<Vec<_>>();
    expected.sort();
    assert_eq!(report.alias_collisions.len(), 2);
    assert!(report
        .alias_collisions
        .iter()
        .all(|collision| collision.alias_key == "dan"));

    match store
        .resolve_entity_surface(&scope, "Dan", None, &[], Some(10))
        .unwrap()
    {
        EntityResolution::Ambiguous(mut ids) => {
            ids.sort();
            assert_eq!(ids, expected);
        }
        other => panic!("expected ambiguous, got {other:?}"),
    }
    assert_eq!(
        store.scan_candidates(&scope, usize::MAX).unwrap(),
        Vec::new()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unknown_surface_becomes_one_candidate_then_confirms() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_candidate");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let first = store
        .resolve_entity_surface(&scope, "Priya", None, &["claim_a".to_string()], Some(10))
        .unwrap();
    let EntityResolution::Candidate(candidate) = first else {
        panic!("expected a candidate");
    };
    assert!(candidate.id.starts_with("ent_cand_"));
    assert!(!candidate.confirmed);
    assert_eq!(candidate.origin, EntityOrigin::Extracted);
    assert_eq!(candidate.source_claim_ids, vec!["claim_a".to_string()]);

    let second = store
        .resolve_entity_surface(&scope, "priya", None, &["claim_b".to_string()], Some(20))
        .unwrap();
    let EntityResolution::Candidate(again) = second else {
        panic!("expected the same candidate");
    };
    assert_eq!(again.id, candidate.id);
    assert_eq!(
        again.source_claim_ids,
        vec!["claim_a".to_string(), "claim_b".to_string()]
    );
    assert_eq!(
        store
            .scan_candidates(&scope, usize::MAX)
            .unwrap()
            .into_iter()
            .map(|entity| entity.id)
            .collect::<Vec<_>>(),
        vec![candidate.id.clone()]
    );

    let confirmed = store.confirm_entity(&scope, &candidate.id).unwrap();
    assert!(confirmed.confirmed);
    assert_eq!(confirmed.origin, EntityOrigin::Manual);
    assert!(store
        .scan_candidates(&scope, usize::MAX)
        .unwrap()
        .is_empty());
    assert!(store.confirm_entity(&scope, &candidate.id).is_err());
    assert!(store
        .confirm_entity(&scope, &"ent_missing".to_string())
        .is_err());

    assert!(matches!(
        store
            .resolve_entity_surface(&scope, "Priya", None, &[], Some(30))
            .unwrap(),
        EntityResolution::Confirmed(entity) if entity.id == candidate.id
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn merging_a_candidate_rebinds_its_claims_to_the_confirmed_entity() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_merge");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let seeded = store
        .seed_entities(&scope, vec![directory_input("7", "Priya Rao", &["prao"])])
        .unwrap();
    let confirmed_id = seeded.entities[0].id.clone();

    let EntityResolution::Candidate(candidate) = store
        .resolve_entity_surface(
            &scope,
            "Priya",
            None,
            &["claim_priya".to_string()],
            Some(10),
        )
        .unwrap()
    else {
        panic!("expected a candidate");
    };

    let claim = make_claim(
        &scope,
        "claim_priya_manager",
        "Priya",
        "manager",
        Some("Dan Ortiz"),
        100,
        ClaimKind::Fact,
        ClaimPolarity::Affirmative,
    );
    store.append_claim(&claim, None).unwrap();
    let before = store
        .claims_by_ids(&scope, std::slice::from_ref(&claim.id))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    assert_eq!(before.subject_entity_id, Some(candidate.id.clone()));

    let report = store
        .merge_entities(&scope, &candidate.id, &confirmed_id, 100)
        .unwrap();
    assert_eq!(report.from, candidate.id);
    assert_eq!(report.into, confirmed_id);
    assert_eq!(report.claims_rebound, 1);
    assert_eq!(report.rules_rebound, 0);

    let expected_slot_id = canonical_slot_id(Some(&confirmed_id), "priya", "manager");
    let after = store
        .claims_by_ids(&scope, std::slice::from_ref(&claim.id))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    assert_eq!(after.subject_entity_id, Some(confirmed_id.clone()));
    assert_eq!(after.slot_id, Some(expected_slot_id.clone()));
    assert!(report.slots_touched.contains(&expected_slot_id));

    let merged_away = fetch_entity(&store, &candidate.id);
    assert_eq!(merged_away.status, MemoryStatus::Superseded);
    assert_eq!(merged_away.merged_into_id, Some(confirmed_id.clone()));

    assert!(matches!(
        store
            .resolve_entity_surface(&scope, "Priya", None, &[], Some(110))
            .unwrap(),
        EntityResolution::Confirmed(entity) if entity.id == confirmed_id
    ));

    let slot = store
        .scan_slots(&scope, usize::MAX, Some(100))
        .unwrap()
        .into_iter()
        .find(|slot| slot.slot_key == expected_slot_id)
        .expect("merged slot exists");
    assert_eq!(slot.subject_entity_id, Some(confirmed_id.clone()));
    let state = store
        .scan_state_records(&scope, usize::MAX, Some(100))
        .unwrap()
        .into_iter()
        .find(|state| state.slot_id.as_deref() == Some(expected_slot_id.as_str()))
        .expect("merged slot is projected");
    assert_eq!(state.object_value.as_deref(), Some("Dan Ortiz"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_merge_that_would_collide_with_a_third_confirmed_entity_fails() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_merge_collision");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let seeded = store
        .seed_entities(&scope, vec![directory_input("1", "Dan Ortiz", &["dortiz"])])
        .unwrap();
    let target_id = seeded.entities[0].id.clone();

    let EntityResolution::Candidate(candidate) = store
        .resolve_entity_surface(&scope, "Danny", None, &[], Some(10))
        .unwrap()
    else {
        panic!("expected a candidate");
    };

    let third = store
        .seed_entities(&scope, vec![directory_input("2", "Danny Vega", &["danny"])])
        .unwrap();
    let third_id = third.entities[0].id.clone();
    assert_eq!(third.alias_collisions.len(), 0);

    let error = store
        .merge_entities(&scope, &candidate.id, &target_id, 100)
        .unwrap_err();
    assert!(error.message().contains(&target_id), "{error:?}");
    assert!(error.message().contains(&third_id), "{error:?}");

    assert_eq!(
        alias_keys_for_entity(&store, &scope, &target_id),
        vec!["dan ortiz".to_string(), "dortiz".to_string()]
    );
    assert_eq!(
        fetch_entity(&store, &candidate.id).status,
        MemoryStatus::Active
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn entity_registry_round_trips_through_the_json_api() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_json_api");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();
    let scope_json = serde_json::to_string(&scope).unwrap();

    let seeded = serde_json::from_str::<SeedReport>(
        &store
            .seed_entities_json(
                &scope_json,
                &serde_json::to_string(&vec![directory_input("9", "Ana Diaz", &["adiaz"])])
                    .unwrap(),
            )
            .unwrap(),
    )
    .unwrap();
    let confirmed_id = seeded.entities[0].id.clone();

    let resolved = serde_json::from_str::<EntityResolution>(
        &store
            .resolve_entity_surface_json(&scope_json, "adiaz", Some("person"), "[]", Some(10))
            .unwrap(),
    )
    .unwrap();
    assert!(
        matches!(resolved, EntityResolution::Confirmed(ref entity) if entity.id == confirmed_id)
    );

    let candidate = serde_json::from_str::<EntityResolution>(
        &store
            .resolve_entity_surface_json(&scope_json, "Anita", None, r#"["claim_x"]"#, Some(20))
            .unwrap(),
    )
    .unwrap();
    let EntityResolution::Candidate(candidate) = candidate else {
        panic!("expected a candidate");
    };
    let listed = serde_json::from_str::<Vec<EntityRecord>>(
        &store.scan_candidates_json(&scope_json, 10).unwrap(),
    )
    .unwrap();
    assert_eq!(listed.len(), 1);

    let confirmed = serde_json::from_str::<EntityRecord>(
        &store
            .confirm_entity_json(&scope_json, &candidate.id)
            .unwrap(),
    )
    .unwrap();
    assert!(confirmed.confirmed);

    let report = serde_json::from_str::<MergeReport>(
        &store
            .merge_entities_json(&scope_json, &candidate.id, &confirmed_id, 100)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(report.from, candidate.id);
    assert_eq!(report.into, confirmed_id);
    assert_eq!(report.claims_rebound, 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn opening_a_store_written_before_the_entity_columns_migrates_its_schema() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_schema_migration");
    let scope = scope();
    drop(MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap());

    // Re-create the two collections with the schema a store written before this diff had.
    for (collection, mut schema, dropped) in [
        (
            ENTITIES_COLLECTION,
            crate::schema::entity_schema(3),
            vec![
                "origin",
                "confirmed",
                "external_source",
                "external_id",
                "merged_into_id",
            ],
        ),
        (
            CLAIMS_COLLECTION,
            crate::schema::claim_schema(3),
            vec!["subject_entity_type"],
        ),
    ] {
        let path = dir.join(collection);
        std::fs::remove_dir_all(&path).unwrap();
        schema
            .fields
            .retain(|field| !dropped.contains(&&*field.name));
        drop(Collection::create_and_open(&path, schema, CollectionOptions::default()).unwrap());
    }

    let store = MemoryStore::open(&dir, CollectionOptions::default()).unwrap();
    let seeded = store
        .seed_entities(&scope, vec![directory_input("1", "Nia Blake", &["nia"])])
        .unwrap();
    assert!(seeded.entities[0].confirmed);
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_after_migration",
                "Nia Blake",
                "role",
                Some("staff engineer"),
                10,
                ClaimKind::Fact,
                ClaimPolarity::Affirmative,
            ),
            None,
        )
        .unwrap();

    assert_eq!(store.scan_entities(&scope, usize::MAX).unwrap().len(), 1);
    assert_eq!(
        store.scan_claims(&scope, usize::MAX, None).unwrap().len(),
        1
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn entity_mutations_go_through_the_state_mutation_journal() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_journal");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let seeded = store
        .seed_entities(
            &scope,
            vec![directory_input("3", "Omar Reyes", &["oreyes"])],
        )
        .unwrap();
    let confirmed_id = seeded.entities[0].id.clone();
    let EntityResolution::Candidate(candidate) = store
        .resolve_entity_surface(&scope, "Omar R", None, &[], Some(10))
        .unwrap()
    else {
        panic!("expected a candidate");
    };
    assert!(!dir.join(".state-mutation-journal.json").exists());

    // `begin_state_mutation_journal` refuses to overwrite an open journal, so a pre-placed one
    // makes every journaled write fail: a mutation that skipped the journal would succeed here.
    std::fs::write(dir.join(".state-mutation-journal.json"), "{}").unwrap();
    for error in [
        store
            .seed_entities(&scope, vec![directory_input("4", "Vera Lin", &[])])
            .unwrap_err(),
        store
            .resolve_entity_surface(&scope, "Brand New Surface", None, &[], Some(20))
            .unwrap_err(),
        store.confirm_entity(&scope, &candidate.id).unwrap_err(),
        store
            .merge_entities(&scope, &candidate.id, &confirmed_id, 30)
            .unwrap_err(),
    ] {
        assert!(
            error.message().contains("state mutation journal"),
            "{error:?}"
        );
    }
    assert_eq!(store.scan_entities(&scope, usize::MAX).unwrap().len(), 2);
    assert!(!fetch_entity(&store, &candidate.id).confirmed);
    std::fs::remove_file(dir.join(".state-mutation-journal.json")).unwrap();

    let report = store
        .merge_entities(&scope, &candidate.id, &confirmed_id, 40)
        .unwrap();
    assert_eq!(report.into, confirmed_id);
    assert!(!dir.join(".state-mutation-journal.json").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_rule_bound_on_a_candidate_keeps_firing_after_the_merge() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_merge_rule_rebind");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let seeded = store
        .seed_entities(&scope, vec![directory_input("5", "Acme Supply", &["acme"])])
        .unwrap();
    let confirmed_id = seeded.entities[0].id.clone();
    let EntityResolution::Candidate(candidate) = store
        .resolve_entity_surface(&scope, "Acme Co", None, &[], Some(10))
        .unwrap()
    else {
        panic!("expected a candidate");
    };

    store
        .add_rule(RuleInput {
            id: Some("rule_acme_price_mirror".to_string()),
            scope: scope.clone(),
            status: MemoryStatus::Active,
            visibility: Visibility::Private,
            policy_tags: Vec::new(),
            trigger_subject_key: "acme co".to_string(),
            trigger_predicate_key: "price".to_string(),
            target_subject_key: "quote q1".to_string(),
            target_predicate_key: "amount".to_string(),
            trigger_slot_id: None,
            target_slot_id: None,
            trigger_subject: Some("Acme Co".to_string()),
            trigger_predicate: Some("price".to_string()),
            target_subject: Some("Quote Q1".to_string()),
            target_predicate: Some("amount".to_string()),
            target_match: RuleTargetMatch::ExactSlot,
            activation: RuleActivation::ContinuousProjection,
            action: RuleAction::DeriveValue,
            value_template: Some("{value}".to_string()),
            value: None,
            source_span_ids: vec!["span_rule_acme".to_string()],
            source_episode_ids: vec!["ep_rule_acme".to_string()],
            valid_from_ms: Some(0),
            valid_to_ms: None,
            confidence: Some(1.0),
        })
        .unwrap();

    let report = store
        .merge_entities(&scope, &candidate.id, &confirmed_id, 100)
        .unwrap();
    assert_eq!(report.rules_rebound, 1);

    let rule = store
        .scan_rules(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|rule| rule.id == "rule_acme_price_mirror")
        .expect("the rule survives the merge");
    let expected_trigger_slot = canonical_slot_id(Some(&confirmed_id), "acme co", "price");
    assert_eq!(rule.trigger_subject_entity_id, Some(confirmed_id.clone()));
    assert_eq!(rule.trigger_slot_id, Some(expected_trigger_slot.clone()));
    assert_eq!(rule.trigger_binding_status, RuleBindingStatus::Bound);
    assert!(report.slots_touched.contains(&expected_trigger_slot));

    // A change on the trigger still propagates to the target through the merged binding.
    store
        .append_claim(
            &make_claim(
                &scope,
                "claim_acme_price",
                "Acme Co",
                "price",
                Some("$150"),
                110,
                ClaimKind::Fact,
                ClaimPolarity::Affirmative,
            ),
            None,
        )
        .unwrap();
    store.refresh_state_projection(&scope, None).unwrap();
    let derived = store
        .scan_state_records(&scope, usize::MAX, None)
        .unwrap()
        .into_iter()
        .find(|state| state.predicate.as_deref() == Some("amount"))
        .expect("the dependent slot was derived");
    assert_eq!(derived.object_value.as_deref(), Some("$150"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn re_seeding_a_merged_away_directory_entity_refreshes_its_target() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_reseed_after_merge");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let a = store
        .seed_entities(&scope, vec![directory_input("a", "Rin Sato", &["rin"])])
        .unwrap()
        .entities[0]
        .id
        .clone();
    let b = store
        .seed_entities(&scope, vec![directory_input("b", "Rin M Sato", &[])])
        .unwrap()
        .entities[0]
        .id
        .clone();
    store.merge_entities(&scope, &a, &b, 100).unwrap();

    let reseeded = store
        .seed_entities(&scope, vec![directory_input("a", "Rin Sato", &["rin"])])
        .unwrap();
    assert_eq!(reseeded.entities.len(), 1);
    assert_eq!(reseeded.entities[0].id, b, "the merge target is refreshed");
    assert!(reseeded.alias_collisions.is_empty());
    assert_eq!(fetch_entity(&store, &a).status, MemoryStatus::Superseded);

    for surface in ["Rin Sato", "rin", "Rin M Sato"] {
        assert!(
            matches!(
                store
                    .resolve_entity_surface(&scope, surface, None, &[], Some(110))
                    .unwrap(),
                EntityResolution::Confirmed(ref entity) if entity.id == b
            ),
            "{surface} did not resolve to the merge target"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_surface_resolves_to_its_owner_whatever_type_the_caller_guesses() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_type_guess");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let EntityResolution::Candidate(first) = store
        .resolve_entity_surface(&scope, "Atlas", Some("project"), &[], Some(10))
        .unwrap()
    else {
        panic!("expected a candidate");
    };
    // A second, differently typed guess at the same surface must not mint a rival candidate.
    let EntityResolution::Candidate(second) = store
        .resolve_entity_surface(&scope, "Atlas", Some("vendor"), &[], Some(20))
        .unwrap()
    else {
        panic!("expected the same candidate");
    };
    assert_eq!(second.id, first.id);
    assert_eq!(
        store.scan_candidates(&scope, usize::MAX).unwrap().len(),
        1,
        "a differently typed guess minted a second candidate"
    );
    assert!(matches!(
        store
            .resolve_entity_surface(&scope, "Atlas", None, &[], Some(30))
            .unwrap(),
        EntityResolution::Candidate(entity) if entity.id == first.id
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_entity_with_two_aliases_resolves_to_one_candidate_owning_both() {
    let _guard = crate::TEST_STORE_MUTEX.lock().unwrap();
    let dir = temp_dir("entities_resolve_unit");
    let scope = scope();
    let store = MemoryStore::create(&dir, 3, CollectionOptions::default()).unwrap();

    let EntityResolution::Candidate(candidate) = store
        .resolve_entity(
            &scope,
            "Dana Scully",
            &["Dana S".to_string(), "scully".to_string()],
            Some("person"),
            &["claim_dana".to_string()],
            Some(10),
        )
        .unwrap()
    else {
        panic!("expected a candidate");
    };
    assert_eq!(store.scan_candidates(&scope, usize::MAX).unwrap().len(), 1);
    assert_eq!(
        alias_keys_for_entity(&store, &scope, &candidate.id),
        vec![
            "dana s".to_string(),
            "dana scully".to_string(),
            "scully".to_string()
        ]
    );
    for surface in ["Dana S", "scully", "Dana Scully"] {
        assert!(matches!(
            store
                .resolve_entity_surface(&scope, surface, None, &[], Some(20))
                .unwrap(),
            EntityResolution::Candidate(ref entity) if entity.id == candidate.id
        ));
    }

    let _ = std::fs::remove_dir_all(&dir);
}
