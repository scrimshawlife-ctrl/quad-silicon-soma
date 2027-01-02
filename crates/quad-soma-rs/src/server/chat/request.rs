//! Build the immutable per-turn inputs once. No model decoding or client I/O.
use super::super::ProxyState;
use crate::constraints::has_verifiable_constraints;
use crate::http::{http_request, ParsedUrl};
use crate::npu::{rerank_chunks_systemone, sanitize_tool_schemas_semantic, NpuConfig};
use crate::rolm::{route_messages_hybrid, SemanticRanker};
use crate::rsi_galaxy::{
    compact_oversized_tool_messages, needs_baseline_delta_guidance, select_active_modules,
    BASELINE_DELTA_GUIDANCE,
};
use crate::tool_guard::{
    declared_tool_names, is_write_tool_name, sanitize_tool_schemas, spotlight_messages,
};
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Scan {
    Skip,
    Before,
    Parallel,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Route {
    DirectStream,
    SpeculativeStream,
    Buffered { scan: Scan, stream: bool },
}

impl Route {
    fn choose(stream: bool, tools: bool, history: bool, constrained: bool, scan: Scan) -> Self {
        if stream && !constrained {
            if !history && !tools {
                return Self::DirectStream;
            }
            if history && scan == Scan::Parallel {
                return Self::SpeculativeStream;
            }
        }
        Self::Buffered { scan, stream }
    }
}

pub(super) struct Turn {
    pub route: Route,
    pub user_prompt: String,
    pub orig_messages: Vec<Value>,
    pub tools_spec: Vec<Value>,
    pub has_tool_outputs: bool,
    pub constrained: bool,
    pub routed_for_scan: Vec<Value>,
    pub spotted: Vec<Value>,
    // Model options without the original (potentially very large) conversation.
    options: Value,
}

impl Turn {
    pub fn payload(&self, messages: &[Value], stream: bool) -> Value {
        let mut p = self.options.clone();
        p["stream"] = stream.into();
        p["messages"] = Value::Array(messages.to_vec());
        if !stream {
            p.as_object_mut().unwrap().remove("stream_options");
        }
        p
    }

    pub fn text_only(&self, messages: &[Value], stream: bool) -> Value {
        let mut p = self.payload(messages, stream);
        let obj = p.as_object_mut().unwrap();
        obj.remove("tools");
        obj.remove("tool_choice");
        obj.remove("parallel_tool_calls");
        p
    }

    pub fn allows_tool_deltas(&self) -> bool {
        !self.tools_spec.is_empty() && self.options["tool_choice"] != "none"
    }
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

pub(super) async fn prepare(state: &ProxyState, mut payload: Value) -> Result<Turn, String> {
    if !payload.is_object() {
        return Err("chat body must be an object".into());
    }
    let want_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let orig_messages = match payload["messages"].take() {
        Value::Array(messages) => messages,
        _ => return Err("chat messages must be an array".into()),
    };
    let raw_tools_spec = payload
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let (mut tools_spec, mut mcp_poison_count, mut mcp_poison_names) =
        sanitize_tool_schemas(&raw_tools_spec);
    if !tools_spec.is_empty() {
        let (sem_tools, sem_cnt, sem_names) =
            sanitize_tool_schemas_semantic(&state.npu_cfg, &tools_spec).await;
        if sem_cnt > 0 {
            tools_spec = sem_tools;
            mcp_poison_count += sem_cnt;
            for n in sem_names {
                if !mcp_poison_names.contains(&n) {
                    mcp_poison_names.push(n);
                }
            }
        }
    }
    if mcp_poison_count > 0 {
        payload["tools"] = Value::Array(tools_spec.clone());
        state
            .telemetry
            .inc_mcp_schema_poison_blocked(mcp_poison_count as u64);
        state.telemetry.push_event(
            "mcp_schema_block",
            0.0,
            format!("sanitized_tools={}", mcp_poison_names.join(",")),
            Some(1.0),
        );
    }
    let has_tools = !tools_spec.is_empty();
    let has_tool_outputs = orig_messages
        .iter()
        .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"));
    let user_prompt = last_user_prompt(&orig_messages);

    // Override model only if empty.
    if payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .is_empty()
    {
        payload["model"] = Value::String(state.upstream_model.clone());
    }

    let constrained = has_verifiable_constraints(&user_prompt);
    let scan = if !has_tool_outputs || !state.npu_cfg.enabled || !state.npu_cfg.immune_enabled {
        Scan::Skip
    } else if state.npu_cfg.parallel_immune {
        Scan::Parallel
    } else {
        Scan::Before
    };
    let route = Route::choose(want_stream, has_tools, has_tool_outputs, constrained, scan);
    // RSI-Galaxy 5-module selective activation.
    let active_mods =
        select_active_modules(&state.rsi_policy, &user_prompt, &orig_messages, has_tools);
    // Match Soma's exact system prompt ordering: caller_system FIRST, soul_md, then tools_md (ONLY when has_tools).
    let mut soma_parts = Vec::new();
    if !state.soul_md.is_empty() {
        soma_parts.push(state.soul_md.as_str());
    }
    if has_tools && !state.tools_md.is_empty() {
        soma_parts.push(state.tools_md.as_str());
    }
    let soma_system = soma_parts.join("\n\n");

    let mut caller_system = Vec::new();
    let mut messages = Vec::with_capacity(orig_messages.len());
    for m in &orig_messages {
        if m.get("role").and_then(|r| r.as_str()) == Some("system") {
            if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
                if !c.is_empty() {
                    caller_system.push(c.to_string());
                }
            }
        } else {
            messages.push(m.clone());
        }
    }
    let mut all_sys: Vec<String> = caller_system;
    if !soma_system.is_empty() {
        all_sys.push(soma_system);
    }
    if active_mods.contains(&"plan") && !state.rsi_policy.plan_guidance.is_empty() {
        all_sys.push(state.rsi_policy.plan_guidance.clone());
    } else if state.rsi_policy.enabled && needs_baseline_delta_guidance(&user_prompt) {
        all_sys.push(BASELINE_DELTA_GUIDANCE.to_string());
    }
    let routed_for_scan = route_context(
        state,
        &user_prompt,
        messages,
        has_tool_outputs,
        &tools_spec,
        active_mods.contains(&"compact"),
    )
    .await;
    let mut spotted = spotlight_messages(&routed_for_scan);
    if !all_sys.is_empty() {
        spotted.insert(
            0,
            json!({"role": "system", "content": all_sys.join("\n\n")}),
        );
    }
    Ok(Turn {
        route,
        options: payload,
        user_prompt,
        orig_messages,
        tools_spec,
        has_tool_outputs,
        constrained,
        routed_for_scan,
        spotted,
    })
}

// Adapt System 1 at the composition boundary. ROLM remains backend-independent.
impl SemanticRanker for NpuConfig {
    fn enabled(&self) -> bool {
        self.enabled && self.systemone_url.is_some()
    }

    fn cache_namespace(&self) -> String {
        // Include endpoints, models and cascade policy, never authentication material.
        format!(
            "{:?}",
            (
                &self.systemone_url,
                &self.cascade_edge_url,
                &self.decision_model,
                &self.edge_model
            )
        )
    }

    async fn rank(&self, query: &str, snippets: &[String]) -> Result<(Vec<usize>, bool), String> {
        let (positions, escalated, _, _) = rerank_chunks_systemone(self, query, snippets).await?;
        Ok((positions, escalated))
    }
}

struct HybridSemanticRanker<'a> {
    dense_url: Option<&'a ParsedUrl>,
    npu: &'a NpuConfig,
    top_k: usize,
}

impl SemanticRanker for HybridSemanticRanker<'_> {
    fn enabled(&self) -> bool {
        self.dense_url.is_some() || self.npu.enabled()
    }

    fn cache_namespace(&self) -> String {
        format!(
            "dense={:?}|npu={}",
            self.dense_url.map(|u| (&u.host, u.port, &u.path)),
            self.npu.cache_namespace()
        )
    }

    fn max_candidates(&self, default: usize) -> usize {
        if self.dense_url.is_some() {
            64
        } else {
            default
        }
    }

    async fn rank(&self, query: &str, snippets: &[String]) -> Result<(Vec<usize>, bool), String> {
        if let Some(url) = self.dense_url {
            let body = serde_json::to_vec(&json!({
                "query": query,
                "snippets": snippets,
                "top_k": self.top_k,
            }))
            .map_err(|e| e.to_string())?;
            if let Ok((200, resp_bytes)) = http_request(
                "POST",
                url,
                &[("Content-Type", "application/json")],
                &body,
                3.0,
            )
            .await
            {
                if let Ok(v) = serde_json::from_slice::<Value>(&resp_bytes) {
                    if let Some(arr) = v.get("positions").and_then(|p| p.as_array()) {
                        let positions: Vec<usize> = arr
                            .iter()
                            .filter_map(|x| x.as_u64().map(|n| n as usize))
                            .filter(|&i| i < snippets.len())
                            .collect();
                        if !positions.is_empty() {
                            return Ok((positions, false));
                        }
                    }
                }
            }
        }
        if self.npu.enabled() {
            self.npu.rank(query, snippets).await
        } else {
            Err("no semantic ranker available".into())
        }
    }
}

async fn route_context(
    state: &ProxyState,
    user_prompt: &str,
    mut messages: Vec<Value>,
    has_tool_outputs: bool,
    tools_spec: &[Value],
    compact: bool,
) -> Vec<Value> {
    let has_write_tool = declared_tool_names(tools_spec)
        .iter()
        .any(|n| is_write_tool_name(n));
    if state.rolm_cfg.enabled && has_tool_outputs {
        let t_rolm = Instant::now();
        let ranker = HybridSemanticRanker {
            dense_url: state.rolm_dense_url.as_ref(),
            npu: &state.npu_cfg,
            top_k: state.rolm_cfg.top_k,
        };
        let rolm_res = route_messages_hybrid(
            &state.rolm_cache,
            &state.rolm_sem_cache,
            &state.rolm_cfg,
            &ranker,
            &messages,
            user_prompt,
            has_write_tool,
        )
        .await;
        if rolm_res.routed_count > 0 {
            messages = rolm_res.messages;
            state.telemetry.record_rolm(
                rolm_res.routed_count as u64,
                rolm_res.cache_hits as u64,
                rolm_res.bytes_in as u64,
                rolm_res.bytes_out as u64,
                rolm_res.semantic_routes as u64,
                rolm_res.semantic_cache_hits as u64,
                rolm_res.semantic_escalations as u64,
            );
            let ratio_pct = if rolm_res.bytes_in > 0 {
                (rolm_res.bytes_out as f64 / rolm_res.bytes_in as f64) * 100.0
            } else {
                100.0
            };
            state.telemetry.push_event(
                "rolm_route",
                t_rolm.elapsed().as_secs_f64() * 1000.0,
                format!(
                    "routed={} cache_hits={} sem={} sem_hits={} esc={} traffic={ratio_pct:.1}% ({}->{})",
                    rolm_res.routed_count,
                    rolm_res.cache_hits,
                    rolm_res.semantic_routes,
                    rolm_res.semantic_cache_hits,
                    rolm_res.semantic_escalations,
                    rolm_res.bytes_in,
                    rolm_res.bytes_out
                ),
                None,
            );
        }
    } else if compact {
        let (compacted, _) =
            compact_oversized_tool_messages(&messages, state.rsi_policy.compact_char_threshold);
        messages = compacted;
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn route_matrix() {
        for mask in 0..16 {
            let (stream, tools, history, constrained) =
                (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0);
            for scan in [Scan::Skip, Scan::Before, Scan::Parallel] {
                let route = Route::choose(stream, tools, history, constrained, scan);
                match route {
                    Route::DirectStream => assert!(stream && !tools && !history && !constrained),
                    Route::SpeculativeStream => {
                        assert!(stream && history && !constrained && scan == Scan::Parallel)
                    }
                    Route::Buffered {
                        scan: mode,
                        stream: s,
                    } => {
                        assert_eq!((mode, s), (scan, stream));
                        assert!(
                            !stream
                                || constrained
                                || (history && scan != Scan::Parallel)
                                || (tools && !history)
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn hybrid_semantic_ranker_uses_dense_http_and_falls_back() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let body = r#"{"positions":[2,0],"cache_hit":false}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let dense_url = ParsedUrl::parse(&format!("http://127.0.0.1:{port}/rank")).unwrap();
        let npu_disabled = NpuConfig {
            enabled: false,
            systemone_url: None,
            cascade_edge_url: None,
            reflex_prefilter_url: None,
            reflex_safe_margin: -0.025,
            reflex_instance_id: "selfforge-35b-prefilter".into(),
            reflex_strip_taints: true,
            decision_model: "d3:nano".into(),
            edge_model: "d3:edge".into(),
            edge_fast_allow_p: 0.05,
            api_key: String::new(),
            timeout_s: 1.0,
            immune_enabled: false,
            verifier_enabled: false,
            max_verifier_retries: 0,
            parallel_immune: false,
            async_verifier_audit: false,
            immune_confidence_threshold: 0.6,
            hijack_tool_prob_threshold: 0.25,
        };
        let ranker = HybridSemanticRanker {
            dense_url: Some(&dense_url),
            npu: &npu_disabled,
            top_k: 2,
        };
        assert!(ranker.enabled());
        let snippets = vec![
            "routine heartbeat".to_string(),
            "normal request ok".to_string(),
            "oom killer terminated pid 9021 failover helios-7".to_string(),
        ];
        let (pos, esc) = ranker.rank("what stopped the process?", &snippets).await.unwrap();
        assert_eq!(pos, vec![2, 0]);
        assert!(!esc);
        srv.await.unwrap();

        // Unreachable dense server with disabled NPU fails cleanly instead of panicking.
        let dead_url = ParsedUrl::parse("http://127.0.0.1:1/rank").unwrap();
        let dead_ranker = HybridSemanticRanker {
            dense_url: Some(&dead_url),
            npu: &npu_disabled,
            top_k: 2,
        };
        assert!(dead_ranker.rank("query", &snippets).await.is_err());
    }
}
