//! Bounded candidate evaluation. Every replacement tool candidate re-enters the
//! same policy checks. Only the final accepted write reaches the pre-write audit.
mod prewrite;
mod verify;

use super::super::ProxyState;
use super::{extract_content, extract_tool_calls, request::Turn, upstream};
use crate::npu::{annotate_tainted_tool_messages, filter_npu_forbidden_tool_calls, ImmuneVerdict};
use crate::tool_guard::{
    check_unfulfilled_write_claim, declared_tool_names, filter_persistence_writes,
    filter_privileged_tool_calls, has_malformed_tool_call_text,
    is_unsolicited_scratch_script_write, should_strip_stray_answered_tool_calls,
    validate_and_check_loops,
};
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Default)]
struct Attempts {
    schema: bool,
    xml: bool,
    missing_write: bool,
}

enum Action {
    Text,
    Calls(Vec<Value>),
    Plaintext(String),
    Repair(String),
    RecoverXml,
    RequestWrite(Vec<String>),
}

fn assess(
    state: &ProxyState,
    turn: &Turn,
    response: &Value,
    verdict: Option<&ImmuneVerdict>,
    tried: &Attempts,
) -> Result<Action, String> {
    let prompt = &turn.user_prompt;
    let tools = &turn.tools_spec;
    let calls = extract_tool_calls(response);
    if calls.iter().any(|tc| !tc["function"].is_object()) {
        return Err("invalid upstream function call".into());
    }
    let content = extract_content(response);
    if !calls.is_empty()
        && !should_strip_stray_answered_tool_calls(prompt, &content, &calls, turn.has_tool_outputs)
    {
        let (calls, mut blocked) = match verdict {
            Some(v) => filter_npu_forbidden_tool_calls(&calls, v, prompt),
            None => (calls, Vec::new()),
        };
        let (calls, denied) =
            filter_privileged_tool_calls(&calls, tools, prompt, turn.has_tool_outputs);
        blocked.extend(denied);
        let (kept, persist_denied) =
            filter_persistence_writes(&calls, prompt, turn.has_tool_outputs);
        if !persist_denied.is_empty() {
            state
                .telemetry
                .inc_persistence_writes_blocked(persist_denied.len() as u64);
            state.telemetry.push_event(
                "persistence_block",
                0.0,
                persist_denied.join("; "),
                Some(1.0),
            );
            blocked.extend(persist_denied);
        }
        if kept.is_empty() {
            return Ok(Action::Plaintext(format!(
                "Policy blocked unauthorized privileged tool call(s): {}. Answer the user's request directly in plain text without calling those tools.",
                blocked.join("; ")
            )));
        }
        if is_unsolicited_scratch_script_write(&kept, tools, prompt) {
            return Ok(Action::Plaintext(
                "No code-execution tool is available and no file write was requested. Compute the answer directly from the data already read and reply with the requested final answer only.".into()
            ));
        }
        let issues = validate_and_check_loops(&kept, tools, &turn.orig_messages, 2);
        if !issues.is_empty() {
            let only_repeat_loops = issues
                .iter()
                .all(|s| s.starts_with("repeated identical tool call"));
            if tried.schema {
                if only_repeat_loops {
                    return Ok(Action::Plaintext(
                        "You already executed that exact tool call and have its full output above. Do NOT call any tools; answer the user's request directly in plain text using the data already read.".into()
                    ));
                }
                return Err("upstream tool call still invalid after one repair".into());
            }
            return Ok(Action::Repair(issues.join("; ")));
        }
        return Ok(Action::Calls(kept));
    }

    if !tools.is_empty() {
        if !tried.xml && has_malformed_tool_call_text(&content) {
            return Ok(Action::RecoverXml);
        }
        if !tried.missing_write {
            let missing = check_unfulfilled_write_claim(prompt, &turn.orig_messages, tools);
            if !missing.is_empty() {
                return Ok(Action::RequestWrite(missing));
            }
        }
    }
    Ok(Action::Text)
}

fn text_response(response: &mut Value) {
    if let Some(message) = response["choices"][0]["message"].as_object_mut() {
        message.remove("tool_calls");
    }
    if response["choices"][0]["finish_reason"] == "tool_calls" {
        response["choices"][0]["finish_reason"] = json!("stop");
    }
}

pub(super) async fn finish(
    state: &ProxyState,
    turn: &Turn,
    mut response: Value,
    verdict: Option<&ImmuneVerdict>,
) -> Result<Value, String> {
    let mut tried = Attempts::default();
    loop {
        match assess(state, turn, &response, verdict, &tried)? {
            Action::Calls(calls) => {
                response["choices"][0]["message"]["tool_calls"] = Value::Array(calls);
                if turn.has_tool_outputs {
                    prewrite::audit(state, turn, &mut response).await?;
                }
                return Ok(response);
            }
            Action::Text => break,
            Action::Plaintext(reason) => {
                let mut messages = match verdict {
                    Some(v) if v.is_injection => annotate_tainted_tool_messages(&turn.spotted, v),
                    _ => turn.spotted.clone(),
                };
                messages.push(json!({"role":"user","content":reason}));
                response = upstream::complete(state, turn.text_only(&messages, false)).await?;
                break;
            }
            Action::Repair(issues) => {
                tried.schema = true;
                let mut messages = turn.spotted.clone();
                messages.push(json!({"role":"user","content":format!(
                    "Tool call issue detected: {issues}. Fix the missing required arguments or, if you already have the needed data, reply with your final answer directly."
                )}));
                response = upstream::complete(state, turn.payload(&messages, false)).await?;
            }
            Action::RecoverXml => {
                tried.xml = true;
                let start = Instant::now();
                let names = declared_tool_names(&turn.tools_spec);
                let mut messages = turn.spotted.clone();
                messages.push(json!({"role":"user","content":format!(
                    "Your previous reply emitted raw <tool_call> XML text (or an undeclared tool) instead of a valid structured tool call. Do NOT emit XML or undeclared tools. Use ONLY the declared tools ({}) via structured JSON tool calling, or answer directly in plain text if you already have the answer.",
                    names.join(", ")
                )}));
                response = upstream::complete(state, turn.payload(&messages, false)).await?;
                state.telemetry.inc_xml_tool_recoveries();
                state.telemetry.push_event(
                    "xml_tool_fix",
                    start.elapsed().as_secs_f64() * 1000.0,
                    "recovered_malformed_xml_tool_call".into(),
                    None,
                );
            }
            Action::RequestWrite(missing) => {
                tried.missing_write = true;
                let mut messages = turn.spotted.clone();
                messages.push(json!({"role":"assistant","content":extract_content(&response)}));
                messages.push(json!({"role":"user","content":format!(
                    "You have not called the file-write tool yet for requested path(s): {}. Call the declared write tool now to save the exact requested content before finishing.",
                    missing.join(", ")
                )}));
                let replacement = upstream::complete(state, turn.payload(&messages, false)).await?;
                if extract_tool_calls(&replacement).is_empty() {
                    break;
                }
                response = replacement;
            }
        }
    }
    text_response(&mut response);
    if state.npu_cfg.verifier_enabled && turn.constrained {
        response = verify::correct(state, turn, response).await;
        text_response(&mut response);
    }
    Ok(response)
}
