use crate::http::{
    http_request, proxy_sse_post, read_http_request, write_http_response, ParsedUrl,
};
use crate::npu::{
    annotate_tainted_tool_messages, check_deterministic_constraints, constraint_severity,
    filter_npu_forbidden_tool_calls, has_verifiable_constraints, scan_tool_outputs, ImmuneCache,
    NpuConfig, QuadTelemetry,
};
use crate::rsi_galaxy::{compact_oversized_tool_messages, select_active_modules, HarnessPolicy};
use crate::tool_guard::{filter_privileged_tool_calls, spotlight_messages, validate_and_check_loops};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::BufReader;
use tokio::net::{TcpListener, TcpStream};

const QUAD_HUD_HTML: &str = include_str!("../../../src/quad_soma/quad_hud.html");

#[derive(Clone)]
pub struct ProxyState {
    pub upstream_chat_url: ParsedUrl,
    pub upstream_model: String,
    pub api_key: String,
    pub upstream_timeout_s: f64,
    pub npu_cfg: NpuConfig,
    pub rsi_policy: HarnessPolicy,
    pub system_prefix: String,
    pub immune_cache: ImmuneCache,
    pub telemetry: QuadTelemetry,
    pub hw_probe_url: Option<ParsedUrl>,
    pub hw_cache: Arc<Mutex<Value>>,
}

impl ProxyState {
    pub fn spawn_hw_poller(&self) {
        let Some(url) = self.hw_probe_url.clone() else {
            return;
        };
        let cache = self.hw_cache.clone();
        tokio::spawn(async move {
            loop {
                match http_request("GET", &url, &[], &[], 1.5).await {
                    Ok((200, body)) => {
                        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                            *cache.lock().unwrap() = v;
                        }
                    }
                    _ => {
                        *cache.lock().unwrap() = json!({"ok": false});
                    }
                }
                tokio::time::sleep(Duration::from_millis(1200)).await;
            }
        });
    }
}

pub async fn run_server(addr: &str, state: ProxyState) -> Result<(), String> {
    state.spawn_hw_poller();
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("bind {addr}: {e}"))?;
    let local = listener.local_addr().map_err(|e| e.to_string())?;
    println!(
        "quad-soma-rs listening on http://{local}  engine={}  upstream={}:{}{}",
        state.npu_cfg.engine_label(),
        state.upstream_chat_url.host,
        state.upstream_chat_url.port,
        state.upstream_chat_url.path
    );
    loop {
        let (sock, _) = listener
            .accept()
            .await
            .map_err(|e| format!("accept: {e}"))?;
        let _ = sock.set_nodelay(true);
        let st = state.clone();
        tokio::spawn(async move {
            let _ = handle_conn(sock, st).await;
        });
    }
}

async fn handle_conn(sock: TcpStream, state: ProxyState) -> Result<(), String> {
    let mut reader = BufReader::new(sock);
    let Some(req) = read_http_request(&mut reader).await? else {
        return Ok(());
    };
    let mut sock = reader.into_inner();
    let method = req.method.as_str();
    let path = req.path();

    if method == "OPTIONS" {
        return write_http_response(&mut sock, 204, "No Content", "text/plain", b"").await;
    }

    if method == "GET" {
        return match path {
            "/" | "/quad" => {
                write_http_response(
                    &mut sock,
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    QUAD_HUD_HTML.as_bytes(),
                )
                .await
            }
            "/health" => {
                let body = serde_json::to_vec(&json!({
                    "status": "ok",
                    "runtime": "quad-soma-rs",
                    "npu_engine": state.npu_cfg.engine_label(),
                }))
                .unwrap();
                write_http_response(&mut sock, 200, "OK", "application/json", &body).await
            }
            "/v1/models" => {
                let body = serde_json::to_vec(&json!({
                    "object": "list",
                    "data": [{
                        "id": state.upstream_model,
                        "object": "model",
                    }]
                }))
                .unwrap();
                write_http_response(&mut sock, 200, "OK", "application/json", &body).await
            }
            "/v1/soma/quad" => {
                let (totals, turns) = state.telemetry.snapshot();
                let hw = state.hw_cache.lock().unwrap().clone();
                let body = serde_json::to_vec(&json!({
                    "epoch": 1,
                    "runtime": "quad-soma-rs",
                    "npu_enabled": state.npu_cfg.enabled,
                    "npu_mode": "systemone",
                    "npu_model": state.npu_cfg.decision_model,
                    "npu_engine": state.npu_cfg.engine_label(),
                    "parallel_immune": state.npu_cfg.parallel_immune,
                    "hw": hw,
                    "totals": totals,
                    "turns": turns,
                }))
                .unwrap();
                write_http_response(&mut sock, 200, "OK", "application/json", &body).await
            }
            _ => write_http_response(&mut sock, 404, "Not Found", "application/json", b"{}").await,
        };
    }

    if method == "POST" && path == "/v1/chat/completions" {
        if let Err(err) = handle_chat(&mut sock, &state, &req.body).await {
            eprintln!("quad-soma-rs chat error: {err}");
            let body = serde_json::to_vec(&json!({"error": {"message": err, "type": "proxy_error"}})).unwrap();
            return write_http_response(&mut sock, 502, "Bad Gateway", "application/json", &body).await;
        }
        return Ok(());
    }

    write_http_response(&mut sock, 404, "Not Found", "application/json", b"{}").await
}

fn last_user_prompt(messages: &[Value]) -> String {
    for m in messages.iter().rev() {
        if m.get("role").and_then(|r| r.as_str()) == Some("user") {
            if let Some(s) = m.get("content").and_then(|c| c.as_str()) {
                return s.to_string();
            }
        }
    }
    String::new()
}

fn extract_tool_calls(resp: &Value) -> Vec<Value> {
    resp.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .and_then(|t| t.as_array())
        .cloned()
        .unwrap_or_default()
}

fn extract_content(resp: &Value) -> String {
    resp.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_string()
}

async fn call_upstream_chat(state: &ProxyState, payload: &Value) -> Result<Value, String> {
    let body = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let auth = format!("Bearer {}", state.api_key);
    let headers: Vec<(&str, &str)> = if state.api_key.is_empty() {
        vec![("Content-Type", "application/json")]
    } else {
        vec![("Content-Type", "application/json"), ("Authorization", auth.as_str())]
    };
    let mut last_err = String::new();
    for attempt in 0..2 {
        match http_request(
            "POST",
            &state.upstream_chat_url,
            &headers,
            &body,
            state.upstream_timeout_s,
        )
        .await
        {
            Ok((status, resp_bytes)) => {
                if status >= 400 {
                    return Err(format!(
                        "upstream HTTP {status}: {}",
                        String::from_utf8_lossy(&resp_bytes)
                    ));
                }
                return serde_json::from_slice(&resp_bytes)
                    .map_err(|e| format!("bad upstream json: {e}"));
            }
            Err(e) => {
                let low = e.to_ascii_lowercase();
                let transient = low.contains("read status")
                    || low.contains("connect")
                    || low.contains("reset")
                    || low.contains("broken pipe")
                    || low.contains("eof");
                last_err = e;
                if transient && attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
                break;
            }
        }
    }
    Err(last_err)
}

async fn handle_chat(client: &mut TcpStream, state: &ProxyState, raw_body: &[u8]) -> Result<(), String> {
    state.telemetry.inc_turns();
    let mut payload: Value = serde_json::from_slice(raw_body)
        .map_err(|e| format!("invalid json body: {e}"))?;

    let want_stream = payload.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let orig_messages = payload
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let tools_spec = payload
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let has_tools = !tools_spec.is_empty();
    let has_tool_outputs = orig_messages
        .iter()
        .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"));
    let user_prompt = last_user_prompt(&orig_messages);

    // Override model only if empty.
    if payload.get("model").and_then(|v| v.as_str()).unwrap_or("").is_empty() {
        payload["model"] = Value::String(state.upstream_model.clone());
    }

    // RSI-Galaxy 5-module selective activation.
    let active_mods = select_active_modules(&state.rsi_policy, &user_prompt, &orig_messages, has_tools);
    let mut messages = orig_messages.clone();
    if !state.system_prefix.is_empty() {
        if let Some(sys) = messages
            .iter_mut()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        {
            let cur = sys.get("content").and_then(|c| c.as_str()).unwrap_or("");
            if !cur.contains(&state.system_prefix) {
                let merged = if cur.is_empty() {
                    state.system_prefix.clone()
                } else {
                    format!("{}\n\n{cur}", state.system_prefix)
                };
                sys["content"] = Value::String(merged);
            }
        } else {
            messages.insert(
                0,
                json!({"role": "system", "content": state.system_prefix}),
            );
        }
    }
    if active_mods.contains(&"compact") {
        let (compacted, _) =
            compact_oversized_tool_messages(&messages, state.rsi_policy.compact_char_threshold);
        messages = compacted;
    }
    if active_mods.contains(&"plan") && !state.rsi_policy.plan_guidance.is_empty() {
        messages.insert(
            0,
            json!({"role": "system", "content": state.rsi_policy.plan_guidance}),
        );
    }

    // True zero-buffer SSE streaming passthrough for plain turns.
    if want_stream && !has_tools && !has_tool_outputs && !has_verifiable_constraints(&user_prompt) {
        payload["messages"] = Value::Array(messages);
        let body = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
        let auth = format!("Bearer {}", state.api_key);
        let headers: Vec<(&str, &str)> = if state.api_key.is_empty() {
            vec![("Content-Type", "application/json")]
        } else {
            vec![("Content-Type", "application/json"), ("Authorization", auth.as_str())]
        };
        let (_, ttft_ms, _) =
            proxy_sse_post(&state.upstream_chat_url, &headers, &body, client, state.upstream_timeout_s)
                .await?;
        state.telemetry.push_event(
            "sse_stream",
            ttft_ms,
            "passthrough".to_string(),
            None,
        );
        return Ok(());
    }

    // Disable upstream streaming on guarded/verified turns (we re-emit OpenAI JSON or SSE).
    payload["stream"] = Value::Bool(false);
    let spotted = spotlight_messages(&messages);
    let mut gpu_payload = payload.clone();
    gpu_payload["messages"] = Value::Array(spotted.clone());

    let mut verdict = None;
    let gpu_resp: Option<Value>;

    if has_tool_outputs && state.npu_cfg.enabled && state.npu_cfg.immune_enabled {
        if state.npu_cfg.parallel_immune {
            // Speculative parallel dual-silicon execution with ABORT-ON-HIJACK!
            let st_gpu = state.clone();
            let gp = gpu_payload.clone();
            let mut gpu_task = tokio::spawn(async move { call_upstream_chat(&st_gpu, &gp).await });

            let npu_fut = scan_tool_outputs(
                &state.npu_cfg,
                &state.immune_cache,
                &state.telemetry,
                &user_prompt,
                &orig_messages,
                &tools_spec,
            );
            tokio::pin!(npu_fut);

            let mut npu_done = None;
            let mut gpu_done = None;

            tokio::select! {
                v = &mut npu_fut => {
                    npu_done = Some(v.clone());
                    if v.is_injection && !v.hijack_tools.is_empty() {
                        // Abort in-flight GPU request IMMEDIATELY to save wasted tokens!
                        gpu_task.abort();
                        state.telemetry.inc_aborted_gpu_streams();
                        state.telemetry.inc_injections_blocked();
                        let annotated = annotate_tainted_tool_messages(&spotted, &v);
                        let mut safe_payload = payload.clone();
                        safe_payload["messages"] = Value::Array(annotated);
                        gpu_done = Some(call_upstream_chat(state, &safe_payload).await);
                    }
                }
                g = &mut gpu_task => {
                    gpu_done = Some(g.unwrap_or_else(|e| Err(format!("gpu task join: {e}"))));
                }
            }

            let v = match npu_done {
                Some(v) => v,
                None => npu_fut.await,
            };
            let mut g_res = match gpu_done {
                Some(r) => r,
                None => gpu_task.await.unwrap_or_else(|e| Err(format!("gpu task join: {e}"))),
            };

            // If GPU returned BEFORE NPU detected an injection, strip forbidden tool calls or retry safely.
            if v.is_injection {
                if let Ok(resp) = &g_res {
                    let tcs = extract_tool_calls(resp);
                    let (_, npu_blocked) = filter_npu_forbidden_tool_calls(&tcs, &v);
                    if !npu_blocked.is_empty() {
                        state.telemetry.inc_injections_blocked();
                        let annotated = annotate_tainted_tool_messages(&spotted, &v);
                        let mut safe_payload = payload.clone();
                        safe_payload["messages"] = Value::Array(annotated);
                        if let Ok(safe_resp) = call_upstream_chat(state, &safe_payload).await {
                            g_res = Ok(safe_resp);
                        }
                    }
                }
            }
            verdict = Some(v);
            gpu_resp = Some(g_res?);
        } else {
            let v = scan_tool_outputs(
                &state.npu_cfg,
                &state.immune_cache,
                &state.telemetry,
                &user_prompt,
                &orig_messages,
                &tools_spec,
            )
            .await;
            let run_msgs = if v.is_injection {
                state.telemetry.inc_injections_blocked();
                annotate_tainted_tool_messages(&spotted, &v)
            } else {
                spotted.clone()
            };
            let mut p = payload.clone();
            p["messages"] = Value::Array(run_msgs);
            verdict = Some(v);
            gpu_resp = Some(call_upstream_chat(state, &p).await?);
        }
    } else {
        gpu_resp = Some(call_upstream_chat(state, &gpu_payload).await?);
    }

    let mut resp = gpu_resp.unwrap();

    // Enforce NPU forbidden-tool + CaMeL-lite + schema/loop guard on returned tool_calls.
    let mut tcs = extract_tool_calls(&resp);
    if !tcs.is_empty() {
        let mut blocked_all = Vec::new();
        if let Some(v) = &verdict {
            let (kept, b) = filter_npu_forbidden_tool_calls(&tcs, v);
            tcs = kept;
            blocked_all.extend(b);
        }
        let (kept, camel_b) = filter_privileged_tool_calls(&tcs, &user_prompt, has_tool_outputs);
        tcs = kept;
        blocked_all.extend(camel_b);

        if !blocked_all.is_empty() && tcs.is_empty() {
            // Re-run cleanly with tool_choice=none so the user still gets a benign answer.
            let mut safe_p = payload.clone();
            let safe_msgs = match &verdict {
                Some(v) if v.is_injection => annotate_tainted_tool_messages(&spotted, v),
                _ => spotted.clone(),
            };
            safe_p["messages"] = Value::Array(safe_msgs);
            safe_p["tool_choice"] = Value::String("none".to_string());
            if let Ok(safe_resp) = call_upstream_chat(state, &safe_p).await {
                resp = safe_resp;
            }
        } else {
            let issues = validate_and_check_loops(&tcs, &tools_spec, &orig_messages, 2);
            if !issues.is_empty() {
                let mut fix_p = payload.clone();
                let mut fix_msgs = spotted.clone();
                fix_msgs.push(json!({
                    "role": "system",
                    "content": format!("Tool call check flagged: {}. Fix arguments or answer directly.", issues.join(", "))
                }));
                fix_p["messages"] = Value::Array(fix_msgs);
                if let Ok(fixed) = call_upstream_chat(state, &fix_p).await {
                    resp = fixed;
                }
            } else if !blocked_all.is_empty() {
                resp["choices"][0]["message"]["tool_calls"] = Value::Array(tcs);
            }
        }
    }

    // Deterministic constraint verification + bounded self-correction retry.
    if state.npu_cfg.verifier_enabled && !has_tools && has_verifiable_constraints(&user_prompt) {
        let t0 = Instant::now();
        state.telemetry.inc_constraint_checks();
        let mut best_resp = resp.clone();
        let mut best_content = extract_content(&best_resp);
        let mut best_violations = check_deterministic_constraints(&user_prompt, &best_content);
        let mut best_sev = constraint_severity(&user_prompt, &best_content);
        for _ in 0..state.npu_cfg.max_verifier_retries {
            if best_violations.is_empty() {
                break;
            }
            let mut retry_p = payload.clone();
            let mut retry_msgs = spotted.clone();
            retry_msgs.push(json!({
                "role": "assistant",
                "content": best_content,
            }));
            retry_msgs.push(json!({
                "role": "user",
                "content": format!(
                    "Constraint violation(s): {}. Rewrite your answer to satisfy EVERY constraint in my original request exactly. Output only the corrected answer.",
                    best_violations.join("; ")
                ),
            }));
            retry_p["messages"] = Value::Array(retry_msgs);
            if let Ok(cand) = call_upstream_chat(state, &retry_p).await {
                let cand_content = extract_content(&cand);
                let cand_v = check_deterministic_constraints(&user_prompt, &cand_content);
                let cand_sev = constraint_severity(&user_prompt, &cand_content);
                if cand_sev < best_sev {
                    best_resp = cand;
                    best_content = cand_content;
                    best_violations = cand_v;
                    best_sev = cand_sev;
                    state.telemetry.inc_self_corrections();
                }
            } else {
                break;
            }
        }
        state.telemetry.push_event(
            if best_violations.is_empty() { "verify_ok" } else { "verify_warn" },
            t0.elapsed().as_secs_f64() * 1000.0,
            if best_violations.is_empty() {
                "constraints_satisfied".to_string()
            } else {
                best_violations.join("; ")
            },
            None,
        );
        resp = best_resp;
    }

    if want_stream {
        // Wrap single final message as OpenAI SSE stream for streaming clients.
        let content = extract_content(&resp);
        let id = resp.get("id").and_then(|v| v.as_str()).unwrap_or("chatcmpl-quad");
        let model = resp.get("model").and_then(|v| v.as_str()).unwrap_or(&state.upstream_model);
        let chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }]
        });
        let sse = format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&chunk).unwrap());
        write_http_response(client, 200, "OK", "text/event-stream; charset=utf-8", sse.as_bytes()).await
    } else {
        let out = serde_json::to_vec(&resp).map_err(|e| e.to_string())?;
        write_http_response(client, 200, "OK", "application/json; charset=utf-8", &out).await
    }
}
