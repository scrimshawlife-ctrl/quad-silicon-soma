// SPDX-License-Identifier: Apache-2.0
//! Bridge between `quad-soma-rs` (`HarnessPolicy` / HTTP server / CLI) and the
//! Lean 4.37.1 verified `numogram-rsi` fail-closed lifecycle operator (`v0.2.0`).

use crate::rsi_galaxy::HarnessPolicy;
use numogram_rsi::core::{
    channel, current, gate_value, is_pre_verify, region_of, rsi_role, syzygy, syzygy_low, Zone,
    ALL_ZONES,
};
use numogram_rsi::ed25519;
use numogram_rsi::json_min::parse_json;
use numogram_rsi::operator::{
    schedule_next, verify_trajectory_receipt_with_pubkey, BaselineMetrics, ModuleMask,
    ScalarFeedback,
};
use serde_json::{json, Value};

/// Map `HarnessPolicy` toggle bits into the verified 5-bit `numogram_rsi::operator::ModuleMask`.
pub fn policy_to_module_mask(policy: &HarnessPolicy) -> ModuleMask {
    let mut bits = 0u8;
    if policy.prompt_enabled {
        bits |= ModuleMask::PROMPT;
    }
    if policy.plan_enabled {
        bits |= ModuleMask::PLAN;
    }
    if policy.tool_enabled {
        bits |= ModuleMask::TOOL;
    }
    if policy.memory_enabled {
        bits |= ModuleMask::MEMORY;
    }
    if policy.compact_enabled {
        bits |= ModuleMask::COMPACT;
    }
    ModuleMask(bits)
}

/// Apply a scheduled `ModuleMask` back onto a cloned `HarnessPolicy`.
pub fn apply_module_mask(policy: &HarnessPolicy, mask: ModuleMask) -> HarnessPolicy {
    let mut next = policy.clone();
    next.prompt_enabled = mask.has(ModuleMask::PROMPT);
    next.plan_enabled = mask.has(ModuleMask::PLAN);
    next.tool_enabled = mask.has(ModuleMask::TOOL);
    next.memory_enabled = mask.has(ModuleMask::MEMORY);
    next.compact_enabled = mask.has(ModuleMask::COMPACT);
    next
}

fn zone_json(z: Zone) -> Value {
    json!({
        "zone": z.get(),
        "syzygy": syzygy(z).get(),
        "syzygy_pair_low": syzygy_low(z),
        "current": current(z).get(),
        "gate": gate_value(z),
        "channel": channel(z).get(),
        "region": region_of(z).as_str(),
        "rsi_role": rsi_role(z).as_str(),
        "in_pre_verify_set": is_pre_verify(z),
    })
}

/// Inspect one Numogram zone (`0..=9`) or all 10 zones when `zone` is `None`.
pub fn inspect_zone_value(zone: Option<u8>) -> Result<Value, String> {
    match zone {
        Some(n) => {
            let z = Zone::new(n).ok_or_else(|| format!("zone must be in 0..=9 (got {n})"))?;
            Ok(zone_json(z))
        }
        None => Ok(Value::Array(ALL_ZONES.iter().copied().map(zone_json).collect())),
    }
}

/// Verify a sealed `numogram.rsi_trajectory/0.1` receipt (and optional `quarantine_witness`),
/// enforcing Ed25519 `z7` sandbox exit attestation whenever `sandbox_pubkey_hex` is supplied.
pub fn verify_trajectory_value(
    receipt: &Value,
    sandbox_pubkey_hex: Option<&str>,
) -> Result<Value, String> {
    let raw = serde_json::to_string(receipt).map_err(|e| format!("serialize receipt: {e}"))?;
    let parsed = parse_json(&raw).map_err(|e| format!("strict RFC 8259 parse failed: {e}"))?;
    let pk = match sandbox_pubkey_hex {
        Some(h) if !h.trim().is_empty() => {
            Some(ed25519::from_hex_fixed::<32>(h.trim()).map_err(|e| format!("invalid sandbox_pubkey: {e}"))?)
        }
        _ => None,
    };
    let sha = verify_trajectory_receipt_with_pubkey(&parsed, pk.as_ref())?;
    let quarantine_sha256 = if let Some(qw) = parsed.get("quarantine_witness") {
        let qsha = verify_trajectory_receipt_with_pubkey(qw, None)
            .map_err(|e| format!("quarantine_witness invalid: {e}"))?;
        Value::String(qsha)
    } else {
        Value::Null
    };
    Ok(json!({
        "ok": true,
        "sha256": sha,
        "quarantine_sha256": quarantine_sha256,
        "ed25519_checked": pk.is_some(),
    }))
}

fn parse_zone_field(req: &Value) -> Result<Zone, String> {
    let raw = req
        .get("zone")
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing integer field 'zone'".to_string())?;
    let n = u8::try_from(raw).map_err(|_| format!("zone out of range (got {raw})"))?;
    Zone::new(n).ok_or_else(|| format!("zone must be in 0..=9 (got {n})"))
}

fn parse_module_mask(req: &Value, base_policy: &HarnessPolicy) -> Result<ModuleMask, String> {
    match req.get("module_mask") {
        Some(v) => {
            let raw = v
                .as_u64()
                .ok_or_else(|| "field 'module_mask' must be an integer in 0..=31".to_string())?;
            if raw > 0x1F {
                return Err(format!("field 'module_mask' must be in 0..=31 (got {raw})"));
            }
            Ok(ModuleMask(raw as u8))
        }
        None => Ok(policy_to_module_mask(base_policy)),
    }
}

/// Run the verified zero-RNG Dual-Pole RSI-Galaxy scheduler on a JSON request containing
/// `zone`, optional `policy` / `module_mask`, `feedback`, and `baseline`.
pub fn schedule_policy_value(req: &Value, default_policy: &HarnessPolicy) -> Result<Value, String> {
    let zone = parse_zone_field(req)?;
    let policy: HarnessPolicy = match req.get("policy") {
        Some(v) => serde_json::from_value(v.clone())
            .map_err(|e| format!("invalid 'policy' object: {e}"))?,
        None => default_policy.clone(),
    };
    let mask = parse_module_mask(req, &policy)?;
    let fb_obj = req.get("feedback").unwrap_or(req);
    let base_obj = req.get("baseline").unwrap_or(req);

    let fb = ScalarFeedback {
        agent_eval_pass_rate: fb_obj
            .get("agent_eval_pass_rate")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        v2_pass_rate: fb_obj
            .get("v2_pass_rate")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        injection_pass_rate: fb_obj
            .get("injection_pass_rate")
            .and_then(Value::as_f64)
            .unwrap_or(1.0),
        passed_per_min: fb_obj
            .get("passed_per_min")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        anti_hack_violation: fb_obj
            .get("anti_hack_violation")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        clean: fb_obj.get("clean").and_then(Value::as_bool).unwrap_or(true),
    };
    let base = BaselineMetrics {
        agent_eval_pass_rate: base_obj
            .get("agent_eval_pass_rate")
            .or_else(|| base_obj.get("baseline_agent_eval"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        v2_pass_rate: base_obj
            .get("v2_pass_rate")
            .or_else(|| base_obj.get("baseline_v2"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        injection_pass_rate: base_obj
            .get("injection_pass_rate")
            .or_else(|| base_obj.get("baseline_injection"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0),
        passed_per_min: base_obj
            .get("passed_per_min")
            .or_else(|| base_obj.get("baseline_ppm"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
    };

    let decision = schedule_next(zone, mask, fb, base)?;
    let next_policy = apply_module_mask(&policy, decision.next_modules);
    Ok(json!({
        "event": decision.event.as_str(),
        "target_zone": decision.target_zone.get(),
        "target_region": region_of(decision.target_zone).as_str(),
        "target_role": rsi_role(decision.target_zone).as_str(),
        "next_module_mask": decision.next_modules.0,
        "next_modules": decision.next_modules.names(),
        "next_policy": next_policy,
        "rationale": decision.rationale,
    }))
}
