#!/usr/bin/env python3
"""Routed extractor: a cheap Claude model extracts every batch; when its own output shows
state machinery (dependency rules, corrections, conditional claims), the batch is re-run on
the strong model and that result is returned. The routing signal is solely the cheap pass's
output — no text classifiers, no benchmark fields."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finch_memory_claude_command as claude_cmd  # noqa: E402
import finch_memory_openai_command as openai_cmd  # noqa: E402


def state_bearing(parsed: dict) -> bool:
    if parsed.get("rules") or parsed.get("corrections"):
        return True
    return any(
        claim.get("activation") == "conditional" for claim in parsed.get("claims", [])
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("purpose", choices=["extractor"])
    parser.add_argument("--cheap-model", default="haiku")
    parser.add_argument("--strong-model", default="opus")
    parser.add_argument("--strong-effort", default="medium")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    schema = openai_cmd.schema_for(args.purpose, request)
    system = openai_cmd.system_prompt(args.purpose, request)
    user = openai_cmd.user_prompt(args.purpose, request)

    cheap, cheap_raw = claude_cmd.call_claude(
        args.cheap_model, "medium", system, user, schema, args.timeout
    )
    if cheap is None:
        refusal = any(
            marker in str(cheap_raw).lower()
            for marker in ("cyber", "safeguard", "policy", "filter", "refus")
        )
        if not refusal:
            # transient/quota failure: die resumable rather than write an empty batch
            sys.exit(1)
        cheap = claude_cmd.empty_response_for(schema)
        cheap["_claude_error_fallback"] = str(cheap_raw)[:200]
    parsed, raw, routed = cheap, cheap_raw, args.cheap_model
    if request.get("phase") in (None, "extract_records") and state_bearing(cheap):
        strong, strong_raw = claude_cmd.call_claude(
            args.strong_model, args.strong_effort, system, user, schema, args.timeout
        )
        if strong is not None:
            parsed, raw, routed = strong, strong_raw, args.strong_model
    parsed["_routed_to"] = routed
    if isinstance(raw, dict):
        usage = raw.get("usage") or {}
        parsed["_claude_usage"] = {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "total_cost_usd": raw.get("total_cost_usd"),
        }
    phase = request.get("phase")
    flags = {
        "bind_slots": "_slot_binder_passes",
        "extract_identity_records": "_identity_extractor_passes",
        "repair_lifecycle_state": "_lifecycle_repair_passes",
        "verify_lifecycle_repair": "_lifecycle_repair_verifier_passes",
        "recover_lifecycle_repair_grounding": "_lifecycle_repair_grounded_recovery_passes",
        "confirm_lifecycle_repair_slot": "_lifecycle_repair_slot_confirmation_passes",
        "resolve_correction_targets": "_correction_target_resolver_passes",
        "repair_dependency_rules": "_dependency_rule_repair_passes",
        "verify_dependency_rule_repair": "_dependency_rule_repair_verifier_passes",
    }
    if phase in flags:
        parsed[flags[phase]] = 1
    else:
        parsed["_extractor_passes"] = 1
        if request.get("known_slots") is not None:
            parsed["supports_slot_binding"] = False
    print(json.dumps(parsed, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
