mod chat;
mod metrics;

use crate::http::{
    http_request, read_http_request, write_http_response, write_http_response_conn, ParsedUrl,
};
use crate::npu::{ImmuneCache, NpuConfig};
use crate::rolm::{RolmCache, RolmConfig, RolmSemanticCache};
use crate::rsi_galaxy::HarnessPolicy;
use crate::telemetry::QuadTelemetry;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::BufReader;
use tokio::net::{TcpListener, TcpStream};

const QUAD_HUD_HTML: &str = include_str!("../../../src/quad_soma/quad_hud.html");

#[derive(Clone)]
pub struct ProxyState {
    pub upstream_chat_url: ParsedUrl,
    pub upstream_model: String,
    pub api_key: String,
    pub upstream_timeout_s: f64,
    pub max_turn_generations: u32,
    pub max_turn_transports: u32,
    pub npu_cfg: NpuConfig,
    pub rolm_cfg: RolmConfig,
    pub rolm_cache: RolmCache,
    pub rolm_sem_cache: RolmSemanticCache,
    pub rolm_dense_url: Option<ParsedUrl>,
    pub rsi_policy: HarnessPolicy,
    pub soul_md: String,
    pub tools_md: String,
    pub immune_cache: ImmuneCache,
    pub telemetry: QuadTelemetry,
    pub hw_probe_url: Option<ParsedUrl>,
    pub hw_cache: Arc<Mutex<Value>>,
    pub reflex_instances_url: Option<ParsedUrl>,
    pub reflex_instances_cache: Arc<Mutex<Value>>,
    pub numogram_swarm: Arc<Mutex<numogram_rsi::swarm::SwarmCoordinator>>,
    pub sandbox_attestor: Option<crate::numogram::SandboxAttestor>,
    pub default_sandbox_pubkey: Option<String>,
}

impl ProxyState {
    fn spawn_hw_poller(&self, tasks: &mut tokio::task::JoinSet<()>) {
        if let Some(url) = self.hw_probe_url.clone() {
            let cache = self.hw_cache.clone();
            tasks.spawn(async move {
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
        if let Some(url) = self.reflex_instances_url.clone() {
            let cache = self.reflex_instances_cache.clone();
            tasks.spawn(async move {
                loop {
                    if let Ok((200, body)) = http_request("GET", &url, &[], &[], 1.5).await {
                        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                            if let Some(inst) = v.get("instances") {
                                *cache.lock().unwrap() = inst.clone();
                            }
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                }
            });
        }
    }
}

pub async fn run_server(addr: &str, state: ProxyState) -> Result<(), String> {
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("bind {addr}: {e}"))?;
    serve(listener, state).await
}

pub(super) async fn serve(listener: TcpListener, state: ProxyState) -> Result<(), String> {
    let state = Arc::new(state);
    // Dropping the listener future also cancels its periodic hardware requests.
    let mut background = tokio::task::JoinSet::new();
    state.spawn_hw_poller(&mut background);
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

async fn handle_conn(sock: TcpStream, state: Arc<ProxyState>) -> Result<(), String> {
    let mut reader = BufReader::new(sock);
    loop {
        let req_opt =
            match tokio::time::timeout(Duration::from_secs(30), read_http_request(&mut reader))
                .await
            {
                Ok(Ok(r)) => r,
                Ok(Err(_)) | Err(_) => return Ok(()),
            };
        let Some(req) = req_opt else {
            return Ok(());
        };
        let keep_alive = req
            .headers
            .get("connection")
            .map(|v| !v.to_ascii_lowercase().contains("close"))
            .unwrap_or(true);
        let method = req.method.as_str().to_string();
        let path = req.path().to_string();

        if method == "OPTIONS" {
            write_http_response_conn(
                reader.get_mut(),
                204,
                "No Content",
                "text/plain",
                b"",
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "GET" {
            match path.as_str() {
                "/" | "/quad" => {
                    write_http_response_conn(
                        reader.get_mut(),
                        200,
                        "OK",
                        "text/html; charset=utf-8",
                        QUAD_HUD_HTML.as_bytes(),
                        keep_alive,
                    )
                    .await?;
                }
                "/health" => {
                    let body = serde_json::to_vec(&json!({
                        "status": "ok",
                        "runtime": "quad-soma-rs",
                        "version": env!("CARGO_PKG_VERSION"),
                        "npu_engine": state.npu_cfg.engine_label(),
                    }))
                    .unwrap();
                    write_http_response_conn(
                        reader.get_mut(),
                        200,
                        "OK",
                        "application/json",
                        &body,
                        keep_alive,
                    )
                    .await?;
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
                    write_http_response_conn(
                        reader.get_mut(),
                        200,
                        "OK",
                        "application/json",
                        &body,
                        keep_alive,
                    )
                    .await?;
                }
                "/metrics" => {
                    let (totals, _) = state.telemetry.snapshot();
                    let hw = state.hw_cache.lock().unwrap().clone();
                    let text = metrics::render(&totals, &hw);
                    write_http_response_conn(
                        reader.get_mut(),
                        200,
                        "OK",
                        "text/plain; version=0.0.4; charset=utf-8",
                        text.as_bytes(),
                        keep_alive,
                    )
                    .await?;
                }
                "/v1/soma/quad" => {
                    let (totals, turns) = state.telemetry.snapshot();
                    let hw = state.hw_cache.lock().unwrap().clone();
                    let system1_instances = state.reflex_instances_cache.lock().unwrap().clone();
                    let body = serde_json::to_vec(&json!({
                        "epoch": 1,
                        "runtime": "quad-soma-rs",
                        "version": env!("CARGO_PKG_VERSION"),
                        "npu_enabled": state.npu_cfg.enabled,
                        "npu_mode": "systemone",
                        "npu_model": state.npu_cfg.decision_model,
                        "npu_engine": state.npu_cfg.engine_label(),
                        "parallel_immune": state.npu_cfg.parallel_immune,
                        "rolm_enabled": state.rolm_cfg.enabled,
                        "rolm_semantic_enabled": state.rolm_cfg.semantic_enabled,
                        "rolm_top_k": state.rolm_cfg.top_k,
                        "hw": hw,
                        "system1_instances": system1_instances,
                        "totals": totals,
                        "turns": turns,
                    }))
                    .unwrap();
                    write_http_response_conn(
                        reader.get_mut(),
                        200,
                        "OK",
                        "application/json",
                        &body,
                        keep_alive,
                    )
                    .await?;
                }
                "/v1/soma/numogram/swarm/status" => {
                    let body = {
                        let coord = state.numogram_swarm.lock().unwrap();
                        serde_json::to_vec(&crate::numogram::swarm_status_value(&coord)).unwrap()
                    };
                    write_http_response_conn(
                        reader.get_mut(),
                        200,
                        "OK",
                        "application/json",
                        &body,
                        keep_alive,
                    )
                    .await?;
                }
                _ => {
                    write_http_response_conn(
                        reader.get_mut(),
                        404,
                        "Not Found",
                        "application/json",
                        b"{}",
                        keep_alive,
                    )
                    .await?;
                }
            }
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "POST" && path == "/v1/soma/specagent/record" {
            let Ok(record) = serde_json::from_slice(&req.body) else {
                write_http_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"error":{"message":"Invalid SpecAgent record"}}"#,
                )
                .await?;
                return Ok(());
            };
            state.telemetry.record_specagent(record);
            let (totals, _) = state.telemetry.snapshot();
            let body = serde_json::to_vec(&json!({"ok": true, "totals": totals})).unwrap();
            write_http_response_conn(
                reader.get_mut(),
                200,
                "OK",
                "application/json",
                &body,
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "POST" && path == "/v1/soma/numogram/verify" {
            let Ok(payload) = serde_json::from_slice::<Value>(&req.body) else {
                write_http_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"Invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let receipt = payload.get("receipt").unwrap_or(&payload);
            let pk = payload
                .get("sandbox_pubkey")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(state.default_sandbox_pubkey.as_deref());
            let (status, reason, body) = match crate::numogram::verify_trajectory_value(receipt, pk) {
                Ok(v) => (200, "OK", v),
                Err(e) => (422, "Unprocessable Entity", json!({"ok": false, "error": e})),
            };
            let body = serde_json::to_vec(&body).unwrap();
            write_http_response_conn(
                reader.get_mut(),
                status,
                reason,
                "application/json",
                &body,
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "POST" && path == "/v1/soma/numogram/attest" {
            let Ok(payload) = serde_json::from_slice::<Value>(&req.body) else {
                write_http_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"Invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let (status, reason, body) = match state.sandbox_attestor.as_ref() {
                Some(attestor) => match attestor.sign_z7_exit_value(&payload) {
                    Ok(v) => (200, "OK", v),
                    Err(e) => (422, "Unprocessable Entity", json!({"ok": false, "error": e})),
                },
                None => (
                    503,
                    "Service Unavailable",
                    json!({"ok": false, "error": "SOMA_SANDBOX_ED25519_SEED is not configured"}),
                ),
            };
            let body = serde_json::to_vec(&body).unwrap();
            write_http_response_conn(
                reader.get_mut(),
                status,
                reason,
                "application/json",
                &body,
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "POST" && path == "/v1/soma/numogram/swarm/step" {
            let Ok(payload) = serde_json::from_slice::<Value>(&req.body) else {
                write_http_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"Invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let result = if payload.get("worker_zones").is_some() {
                crate::numogram::swarm_step_stateless_value(&payload)
            } else {
                let mut coord = state.numogram_swarm.lock().unwrap();
                crate::numogram::swarm_step_stateful(&mut coord, &payload)
            };
            let (status, reason, body) = match result {
                Ok(v) => (200, "OK", v),
                Err(e) => (422, "Unprocessable Entity", json!({"ok": false, "error": e})),
            };
            let body = serde_json::to_vec(&body).unwrap();
            write_http_response_conn(
                reader.get_mut(),
                status,
                reason,
                "application/json",
                &body,
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "POST" && path == "/v1/soma/numogram/schedule" {
            let Ok(payload) = serde_json::from_slice::<Value>(&req.body) else {
                write_http_response(
                    reader.get_mut(),
                    400,
                    "Bad Request",
                    "application/json",
                    br#"{"ok":false,"error":"Invalid JSON body"}"#,
                )
                .await?;
                return Ok(());
            };
            let (status, reason, body) =
                match crate::numogram::schedule_policy_value(&payload, &state.rsi_policy) {
                    Ok(v) => (200, "OK", json!({"ok": true, "decision": v})),
                    Err(e) => (422, "Unprocessable Entity", json!({"ok": false, "error": e})),
                };
            let body = serde_json::to_vec(&body).unwrap();
            write_http_response_conn(
                reader.get_mut(),
                status,
                reason,
                "application/json",
                &body,
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if method == "POST" && path == "/v1/chat/completions" {
            // The reader owns the connection, including any pipelined request bytes.
            // Handle model errors before committing the response. A transport error
            // after that point closes the socket without appending a second status.
            match chat::execute(&state, &req.body).await {
                Ok((reply, deadline)) => {
                    let sent = tokio::time::timeout_at(
                        deadline,
                        reply.send(reader.get_mut(), &state, keep_alive),
                    )
                    .await;
                    if !sent.unwrap_or(Ok(false))? {
                        return Ok(());
                    }
                    continue;
                }
                Err(err) => {
                    eprintln!("quad-soma-rs chat error: {err}");
                    let (status, reason, body) = match crate::budget::limit(&err) {
                        Some(limit) => {
                            let (status, reason) = if limit == "deadline" {
                                (504, "Gateway Timeout")
                            } else {
                                (503, "Service Unavailable")
                            };
                            (
                                status,
                                reason,
                                json!({"error":{"type":"turn_budget","limit":limit,"message":err}}),
                            )
                        }
                        None => (
                            502,
                            "Bad Gateway",
                            json!({"error":{"message":err,"type":"proxy_error"}}),
                        ),
                    };
                    let body = serde_json::to_vec(&body).unwrap();
                    let _ = write_http_response(
                        reader.get_mut(),
                        status,
                        reason,
                        "application/json",
                        &body,
                    )
                    .await;
                    return Ok(());
                }
            }
        }

        write_http_response_conn(
            reader.get_mut(),
            404,
            "Not Found",
            "application/json",
            b"{}",
            keep_alive,
        )
        .await?;
        if !keep_alive {
            return Ok(());
        }
    }
}
