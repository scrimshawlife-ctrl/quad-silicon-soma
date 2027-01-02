// SPDX-License-Identifier: Apache-2.0
//! Bridge between `quad-soma-rs` (`HarnessPolicy` / HTTP server / CLI) and the
//! Lean 4.37.1 verified `numogram-rsi` fail-closed lifecycle operator (`v0.4.0`).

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

/// Independent Ed25519 signing principal used to attest `z7` (`sandbox_verify`) exit transitions.
#[derive(Clone)]
pub struct SandboxAttestor {
    seed: [u8; 32],
    pubkey: [u8; 32],
}

impl SandboxAttestor {
    pub fn from_seed_hex(seed_hex: &str) -> Result<Self, String> {
        let seed = ed25519::from_hex_fixed::<32>(seed_hex.trim())
            .map_err(|e| format!("invalid SOMA_SANDBOX_ED25519_SEED: {e}"))?;
        let pubkey = ed25519::public_key_from_seed(&seed);
        Ok(Self { seed, pubkey })
    }

    pub fn from_env() -> Result<Option<Self>, String> {
        match std::env::var("SOMA_SANDBOX_ED25519_SEED") {
            Ok(v) if !v.trim().is_empty() => Ok(Some(Self::from_seed_hex(&v)?)),
            _ => Ok(None),
        }
    }

    pub fn pubkey_hex(&self) -> String {
        ed25519::to_hex(&self.pubkey)
    }

    /// Sign a domain-separated `numogram-z7-attest-v1` exit claim. Fails closed if `from != 7`.
    pub fn sign_z7_exit_value(&self, req: &Value) -> Result<Value, String> {
        let run_id = req
            .get("run_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing string field 'run_id'".to_string())?;
        let index_u64 = req
            .get("index")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing integer field 'index'".to_string())?;
        let index = usize::try_from(index_u64)
            .map_err(|_| format!("index out of range: {index_u64}"))?;
        let from_u64 = req
            .get("from")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing integer field 'from'".to_string())?;
        let from = u8::try_from(from_u64)
            .map_err(|_| format!("from zone out of range: {from_u64}"))?;
        if from != 7 {
            return Err(format!(
                "sandbox attestation only signs exits from zone 7 (got {from})"
            ));
        }
        let event = req
            .get("event")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing string field 'event'".to_string())?;
        let to_u64 = req
            .get("to")
            .and_then(Value::as_u64)
            .ok_or_else(|| "missing integer field 'to'".to_string())?;
        let to = u8::try_from(to_u64).map_err(|_| format!("to zone out of range: {to_u64}"))?;
        if to >= 10 {
            return Err(format!("to zone must be in 0..=9 (got {to})"));
        }
        let parsed_ev = numogram_rsi::operator::RsiEvent::parse(event)
            .ok_or_else(|| format!("unknown event '{event}'"))?;
        let (_, expected_to) = parsed_ev
            .resolve(Zone::new(from).unwrap())
            .ok_or_else(|| format!("illegal event '{event}' from zone {from}"))?;
        if expected_to.get() != to {
            return Err(format!(
                "transition mismatch: event '{event}' from zone {from} reaches {}, got {to}",
                expected_to.get()
            ));
        }
        let policy_hash = req
            .get("policy_hash")
            .and_then(Value::as_str)
            .unwrap_or("");
        let claim = ed25519::AttestationClaim {
            run_id,
            index,
            from,
            event,
            to,
            policy_hash,
        };
        let msg = ed25519::attestation_message(&claim);
        let sig = ed25519::sign_sandbox_attestation(&self.seed, &claim);
        Ok(json!({
            "ok": true,
            "pubkey_hex": self.pubkey_hex(),
            "signature_hex": ed25519::to_hex(&sig),
            "message": String::from_utf8_lossy(&msg).to_string(),
            "run_id": run_id,
            "index": index,
            "from": from,
            "event": event,
            "to": to,
            "policy_hash": policy_hash,
        }))
    }
}

/// Snapshot the live multi-worker `SwarmCoordinator` state as JSON.
pub fn swarm_status_value(coord: &numogram_rsi::swarm::SwarmCoordinator) -> Value {
    let workers: Vec<Value> = coord
        .workers
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            json!({
                "worker_index": idx,
                "run_id": w.run_id,
                "zone": w.zone.get(),
                "region": region_of(w.zone).as_str(),
                "role": rsi_role(w.zone).as_str(),
                "budget": w.budget,
                "visited_verify": w.visited_verify,
            })
        })
        .collect();
    json!({
        "ok": true,
        "swarm_id": coord.swarm_id,
        "worker_count": coord.workers.len(),
        "contagion_locked": coord.contagion_locked,
        "locked_by": coord.locked_by,
        "events_applied": coord.events_applied,
        "workers": workers,
    })
}

/// Apply one transition to the live stateful `SwarmCoordinator` (with optional `reset_workers`).
pub fn swarm_step_stateful(
    coord: &mut numogram_rsi::swarm::SwarmCoordinator,
    req: &Value,
) -> Result<Value, String> {
    if let Some(reset_n_u64) = req.get("reset_workers").and_then(Value::as_u64) {
        let reset_n = usize::try_from(reset_n_u64)
            .map_err(|_| format!("reset_workers out of range: {reset_n_u64}"))?;
        let budget = usize::try_from(
            req.get("budget_per_worker")
                .and_then(Value::as_u64)
                .unwrap_or(16),
        )
        .map_err(|_| "budget_per_worker out of range".to_string())?;
        let sid = req
            .get("swarm_id")
            .and_then(Value::as_str)
            .unwrap_or("soma-swarm");
        *coord = numogram_rsi::swarm::SwarmCoordinator::new(
            sid,
            reset_n,
            budget,
            ModuleMask(ModuleMask::TOOL),
        );
    }
    let worker_u64 = req
        .get("worker_index")
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing integer field 'worker_index'".to_string())?;
    let worker_index = usize::try_from(worker_u64)
        .map_err(|_| format!("worker_index out of range: {worker_u64}"))?;
    let ev_str = req
        .get("event")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string field 'event'".to_string())?;
    let event = numogram_rsi::operator::RsiEvent::parse(ev_str)
        .ok_or_else(|| format!("unknown event '{ev_str}'"))?;
    let policy_hash = req.get("policy_hash").and_then(Value::as_str).unwrap_or("h0");
    let note = req.get("note").and_then(Value::as_str).unwrap_or("");
    let mask = parse_module_mask(req, &HarnessPolicy::default())?;
    match coord.step(worker_index, event, policy_hash, mask, note) {
        Ok(new_zone) => Ok(json!({
            "ok": true,
            "allowed": true,
            "worker_index": worker_index,
            "event": event.as_str(),
            "new_zone": new_zone.get(),
            "new_region": region_of(new_zone).as_str(),
            "contagion_locked": coord.contagion_locked,
            "locked_by": coord.locked_by,
            "status": swarm_status_value(coord),
        })),
        Err(reason) => Ok(json!({
            "ok": true,
            "allowed": false,
            "worker_index": worker_index,
            "event": event.as_str(),
            "reason": reason,
            "contagion_locked": coord.contagion_locked,
            "locked_by": coord.locked_by,
            "status": swarm_status_value(coord),
        })),
    }
}

/// Evaluate a single stateless multi-worker swarm transition against contagion-lock rules.
pub fn swarm_step_stateless_value(req: &Value) -> Result<Value, String> {
    let zones_arr = req
        .get("worker_zones")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing array field 'worker_zones'".to_string())?;
    if zones_arr.is_empty() {
        return Err("worker_zones must be non-empty".to_string());
    }
    let mut zones: Vec<Zone> = Vec::with_capacity(zones_arr.len());
    for (i, v) in zones_arr.iter().enumerate() {
        let raw = v
            .as_u64()
            .ok_or_else(|| format!("worker_zones[{i}] must be integer 0..=9"))?;
        let z = u8::try_from(raw)
            .ok()
            .and_then(Zone::new)
            .ok_or_else(|| format!("worker_zones[{i}] out of range: {raw}"))?;
        zones.push(z);
    }
    let contagion_locked = req
        .get("contagion_locked")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || zones
            .iter()
            .any(|&z| region_of(z) == numogram_rsi::core::Region::Plex);
    let worker_u64 = req
        .get("worker_index")
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing integer field 'worker_index'".to_string())?;
    let worker_index = usize::try_from(worker_u64)
        .map_err(|_| format!("worker_index out of range: {worker_u64}"))?;
    if worker_index >= zones.len() {
        return Err(format!("worker_index {worker_index} out of bounds"));
    }
    let ev_str = req
        .get("event")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string field 'event'".to_string())?;
    let event = numogram_rsi::operator::RsiEvent::parse(ev_str)
        .ok_or_else(|| format!("unknown event '{ev_str}'"))?;
    let cur = zones[worker_index];
    let Some((_, nxt)) = event.resolve(cur) else {
        return Ok(json!({
            "ok": true,
            "allowed": false,
            "reason": format!("illegal event '{}' from zone {}", event.as_str(), cur.get()),
            "contagion_locked": contagion_locked,
            "worker_zones": zones.iter().map(|z| z.get()).collect::<Vec<_>>(),
        }));
    };
    let blocked_by_lock = contagion_locked
        && region_of(nxt) == numogram_rsi::core::Region::Warp
        && region_of(cur) != numogram_rsi::core::Region::Warp;
    if blocked_by_lock {
        return Ok(json!({
            "ok": true,
            "allowed": false,
            "reason": format!("contagion lock blocks entering Warp zone {}", nxt.get()),
            "contagion_locked": true,
            "worker_zones": zones.iter().map(|z| z.get()).collect::<Vec<_>>(),
        }));
    }
    zones[worker_index] = nxt;
    let new_lock = contagion_locked || region_of(nxt) == numogram_rsi::core::Region::Plex;
    Ok(json!({
        "ok": true,
        "allowed": true,
        "worker_index": worker_index,
        "event": event.as_str(),
        "new_zone": nxt.get(),
        "new_region": region_of(nxt).as_str(),
        "contagion_locked": new_lock,
        "worker_zones": zones.iter().map(|z| z.get()).collect::<Vec<_>>(),
    }))
}
