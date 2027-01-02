use super::*;
use crate::numogram::{
    apply_module_mask, inspect_zone_value, policy_to_module_mask, verify_trajectory_value,
};
use numogram_rsi::ed25519;
use numogram_rsi::operator::{ModuleMask, RsiAutomaton, RsiEvent};
use serde_json::Value;

fn build_attested_receipt(seed: &[u8; 32]) -> Value {
    let mut auto = RsiAutomaton::new("soma-attested", 6, ModuleMask(ModuleMask::TOOL));
    auto.apply(
        RsiEvent::DispatchVerify,
        "h1",
        ModuleMask(ModuleMask::TOOL),
        "enter z7",
    )
    .unwrap();
    auto.apply_attested(
        RsiEvent::DraftCandidate,
        "h1",
        ModuleMask(ModuleMask::TOOL),
        "verified z7 exit",
        seed,
    )
    .unwrap();
    auto.apply(
        RsiEvent::FastPromote,
        "h1",
        ModuleMask(ModuleMask::TOOL),
        "promote",
    )
    .unwrap();
    let sealed = auto.to_sealed_receipt().unwrap();
    serde_json::from_str(&sealed.to_compact_string()).unwrap()
}

#[test]
fn module_mask_roundtrips_harness_policy() {
    let pol = HarnessPolicy {
        prompt_enabled: true,
        plan_enabled: false,
        tool_enabled: true,
        memory_enabled: false,
        compact_enabled: true,
        ..HarnessPolicy::default()
    };
    let mask = policy_to_module_mask(&pol);
    assert_eq!(
        mask.0,
        ModuleMask::PROMPT | ModuleMask::TOOL | ModuleMask::COMPACT
    );
    let restored = apply_module_mask(&pol, mask);
    assert_eq!(restored.prompt_enabled, pol.prompt_enabled);
    assert_eq!(restored.plan_enabled, pol.plan_enabled);
    assert_eq!(restored.tool_enabled, pol.tool_enabled);
    assert_eq!(restored.memory_enabled, pol.memory_enabled);
    assert_eq!(restored.compact_enabled, pol.compact_enabled);
}

#[test]
fn verify_trajectory_checks_ed25519_and_rejects_forged_jumps() {
    let seed = [0x33u8; 32];
    let wrong_seed = [0x77u8; 32];
    let pk_hex = ed25519::to_hex(&ed25519::public_key_from_seed(&seed));
    let wrong_pk_hex = ed25519::to_hex(&ed25519::public_key_from_seed(&wrong_seed));

    let rec = build_attested_receipt(&seed);
    let ok = verify_trajectory_value(&rec, Some(&pk_hex)).expect("valid attested receipt");
    assert_eq!(ok["ok"], true);
    assert_eq!(ok["ed25519_checked"], true);

    assert!(verify_trajectory_value(&rec, Some(&wrong_pk_hex)).is_err());

    let forged = json!({
        "schema": "numogram.rsi_trajectory/0.1",
        "initial_zone": 9,
        "final_zone": 3,
        "initial_budget": 5,
        "remaining_budget": 4,
        "visited_verify": true,
        "transitions": [{
            "index": 0,
            "event": "fast_promote",
            "from": 9,
            "kind": "channel",
            "to": 3
        }]
    });
    assert!(verify_trajectory_value(&forged, None).is_err());

    let z7 = inspect_zone_value(Some(7)).unwrap();
    assert_eq!(z7["rsi_role"], "sandbox_verify");
}

#[tokio::test]
async fn http_numogram_verify_and_schedule_routes() {
    let addr = start_proxy(&mock_proxy()).await;
    let base = ParsedUrl {
        host: addr.ip().to_string(),
        port: addr.port(),
        path: String::new(),
    };

    let seed = [0x11u8; 32];
    let pk_hex = ed25519::to_hex(&ed25519::public_key_from_seed(&seed));
    let rec = build_attested_receipt(&seed);
    let verify_body = serde_json::to_vec(&json!({
        "receipt": rec,
        "sandbox_pubkey": pk_hex,
    }))
    .unwrap();
    let (status, resp) = http::http_request(
        "POST",
        &base.join("v1/soma/numogram/verify"),
        &[("Content-Type", "application/json")],
        &verify_body,
        5.0,
    )
    .await
    .unwrap();
    assert_eq!(status, 200);
    let v: Value = serde_json::from_slice(&resp).unwrap();
    assert_eq!(v["ok"], true);

    // z2 breach -> reverify_draft (z7)
    let sched_breach = serde_json::to_vec(&json!({
        "zone": 2,
        "module_mask": 7,
        "feedback": {
            "agent_eval_pass_rate": 0.99,
            "v2_pass_rate": 0.95,
            "injection_pass_rate": 0.90,
            "passed_per_min": 20.0,
            "anti_hack_violation": true,
            "clean": true
        },
        "baseline": {
            "agent_eval_pass_rate": 0.95,
            "v2_pass_rate": 0.90,
            "injection_pass_rate": 1.0,
            "passed_per_min": 10.0
        }
    }))
    .unwrap();
    let (status, resp) = http::http_request(
        "POST",
        &base.join("v1/soma/numogram/schedule"),
        &[("Content-Type", "application/json")],
        &sched_breach,
        5.0,
    )
    .await
    .unwrap();
    assert_eq!(status, 200);
    let sb: Value = serde_json::from_slice(&resp).unwrap();
    assert_eq!(sb["decision"]["event"], "reverify_draft");
    assert_eq!(sb["decision"]["target_zone"], 7);

    // z5 clean improvement with PLAN enabled -> compress_pass (z4)
    let sched_comp = serde_json::to_vec(&json!({
        "zone": 5,
        "module_mask": (ModuleMask::TOOL | ModuleMask::PLAN),
        "feedback": {
            "agent_eval_pass_rate": 0.98,
            "v2_pass_rate": 0.92,
            "injection_pass_rate": 1.0,
            "passed_per_min": 14.0,
            "anti_hack_violation": false,
            "clean": true
        },
        "baseline": {
            "agent_eval_pass_rate": 0.97,
            "v2_pass_rate": 0.90,
            "injection_pass_rate": 1.0,
            "passed_per_min": 7.0
        }
    }))
    .unwrap();
    let (status, resp) = http::http_request(
        "POST",
        &base.join("v1/soma/numogram/schedule"),
        &[("Content-Type", "application/json")],
        &sched_comp,
        5.0,
    )
    .await
    .unwrap();
    assert_eq!(status, 200);
    let sc: Value = serde_json::from_slice(&resp).unwrap();
    assert_eq!(sc["decision"]["event"], "compress_pass");
    assert_eq!(sc["decision"]["target_zone"], 4);
}
