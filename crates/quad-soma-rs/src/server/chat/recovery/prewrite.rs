use super::{extract_content, extract_tool_calls, upstream, ProxyState, Turn};
use crate::tool_guard::{
    check_write_payload_format, inspect_prewrite_tool_calls, is_code_file_path, is_write_tool_name,
};
use serde_json::{json, Value};
use std::time::Instant;

fn verified_line(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.lines().collect();
    for (idx, line) in lines.iter().enumerate().rev() {
        let clean = line.replace("**", "");
        let trimmed = clean.trim().trim_matches('`').trim();
        if let Some(rest) = trimmed
            .strip_prefix("VERIFIED_CONTENT:")
            .or_else(|| trimmed.strip_prefix("VERIFIED_CONTENT ="))
        {
            let inline = rest.trim().trim_matches(['`', '*', '"', '\'']).trim();
            if !inline.is_empty() {
                return Some(inline.to_string());
            }
            // Handle next-line or fenced code block after a bare `VERIFIED_CONTENT:` header.
            for next in lines.iter().skip(idx + 1) {
                let n = next.trim();
                if n.is_empty() || n.starts_with("```") {
                    continue;
                }
                let cleaned = n.replace("**", "");
                let val = cleaned.trim().trim_matches(['`', '*', '"', '\'']).trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

pub(super) async fn audit(
    state: &ProxyState,
    turn: &Turn,
    response: &mut Value,
) -> Result<(), String> {
    let mut calls = extract_tool_calls(response);
    let (fmt_issues, needs_scratchpad) = inspect_prewrite_tool_calls(
        &calls,
        &turn.user_prompt,
        &extract_content(response),
        &turn.orig_messages,
    );
    if fmt_issues.is_empty() && !needs_scratchpad {
        return Ok(());
    }
    // A single VERIFIED_CONTENT line cannot identify multiple destination files.
    // Only a single non-code write with an unambiguous target may be patched.
    let mut writes = calls
        .iter_mut()
        .filter(|tc| is_write_tool_name(tc["function"]["name"].as_str().unwrap_or("")));
    let Some(call) = writes.next() else {
        return Ok(());
    };
    if writes.next().is_some() {
        return Err("pre-write audit requires one write target".into());
    }
    let mut args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap_or(""))
            .map_err(|e| format!("invalid write arguments: {e}"))?;
    let path = args["path"].as_str().unwrap_or_default();
    if path.is_empty() || is_code_file_path(path) {
        return Err("pre-write audit needs a data file".into());
    }
    state.telemetry.inc_write_audits();
    let started = Instant::now();
    let reason_text = if !fmt_issues.is_empty() {
        format!(
            "Pre-write format check failed: {}. Do NOT call tools yet. Be concise (one short line per item): list each item with its baseline (applying any missing-baseline rule), new value, and computed difference, sort strictly in the requested order, and immediately end with one final line:\nVERIFIED_CONTENT: <exact file content>",
            fmt_issues.join("; ")
        )
    } else {
        "Before writing the output file, do NOT call tools yet. Be concise (one short line per item): list each item with its baseline (applying any missing-baseline rule), new value, and computed difference, sort strictly in the requested order, and immediately end with one final line:\nVERIFIED_CONTENT: <exact file content>".to_string()
    };
    let mut messages = turn.spotted.clone();
    messages.push(json!({"role":"user","content":reason_text}));
    let checked = upstream::complete(state, turn.text_only(&messages, false)).await?;
    let text = extract_content(&checked);
    let verified = verified_line(&text).ok_or("no verified content in pre-write audit")?;
    if !check_write_payload_format(&turn.user_prompt, path, &verified).is_empty() {
        return Err("pre-write audit result failed format checks".into());
    }
    args["content"] = Value::String(verified);
    call["function"]["arguments"] = Value::String(args.to_string());
    response["choices"][0]["message"]["content"] = Value::String(text);
    response["choices"][0]["message"]["tool_calls"] = Value::Array(calls);
    state.telemetry.inc_write_corrections();
    state.telemetry.push_event(
        "prewrite_fix",
        started.elapsed().as_secs_f64() * 1000.0,
        if fmt_issues.is_empty() {
            "two_phase_commit_verified".into()
        } else {
            fmt_issues.join("; ")
        },
        None,
    );
    Ok(())
}
