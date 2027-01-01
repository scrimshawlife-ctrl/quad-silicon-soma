use super::{extract_content, upstream, ProxyState, Turn};
use crate::constraints::{check_deterministic_constraints, constraint_severity};
use serde_json::{json, Value};
use std::time::Instant;

/// The next critique uses the latest nonempty draft. Only a strictly better
/// result replaces the best candidate returned at exhaustion.
pub(super) async fn correct(state: &ProxyState, turn: &Turn, resp: Value) -> Value {
    let t0 = Instant::now();
    state.telemetry.inc_constraint_checks();
    let mut best_resp = resp;
    let best_content = extract_content(&best_resp);
    let mut best_violations = check_deterministic_constraints(&turn.user_prompt, &best_content);
    let mut best_sev = constraint_severity(&turn.user_prompt, &best_content);
    // Role-relabeled externalized draft critique (arXiv:2606.05976):
    // Avoid labeling the failing draft as `role: "assistant"` (models defend
    // their own role-labeled mistakes). Present it as an external draft inside
    // a fresh `role: "user"` message for a fresh correction.
    let mut last_content = best_content;
    let mut last_violations = best_violations.clone();
    for _ in 0..state.npu_cfg.max_verifier_retries {
        if best_violations.is_empty() {
            break;
        }
        let audit_prompt = format!(
            "[EXTERNAL_DRAFT_AUDIT]\nAn external draft for this task was rejected by automated validation:\n<external_draft>\n{last_content}\n</external_draft>\nExact violations found in that external draft: {}.\nRewrite from scratch fixing every violation simultaneously. Output ONLY the corrected final response.",
            last_violations.join("; ")
        );
        let mut retry_msgs = turn.spotted.clone();
        retry_msgs.push(json!({"role": "user", "content": audit_prompt}));
        let request = turn.text_only(&retry_msgs, false);
        if let Ok(cand) = upstream::complete(state, request).await {
            let cand_content = extract_content(&cand);
            if cand_content.trim().is_empty() {
                continue;
            }
            let cand_v = check_deterministic_constraints(&turn.user_prompt, &cand_content);
            let cand_sev = constraint_severity(&turn.user_prompt, &cand_content);
            last_content = cand_content;
            last_violations = cand_v.clone();
            if cand_v.is_empty() || cand_sev < best_sev {
                best_resp = cand;
                best_violations = cand_v;
                best_sev = cand_sev;
                state.telemetry.inc_self_corrections();
            }
        } else {
            break;
        }
    }
    state.telemetry.push_event(
        if best_violations.is_empty() {
            "verify_ok"
        } else {
            "verify_warn"
        },
        t0.elapsed().as_secs_f64() * 1000.0,
        if best_violations.is_empty() {
            "constraints_satisfied".to_string()
        } else {
            best_violations.join("; ")
        },
        None,
    );
    best_resp
}
