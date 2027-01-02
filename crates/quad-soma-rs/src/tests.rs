use crate::constraints::check_deterministic_constraints;
use crate::http::{self, ParsedUrl};
use crate::http::{read_http_request, write_http_response};
use crate::npu::cache_key_blake3;
use crate::npu::{ImmuneCache, NpuConfig};
use crate::receipts;
use crate::rolm::{RolmCache, RolmConfig, RolmSemanticCache};
use crate::rsi_galaxy::HarnessPolicy;
use crate::rsi_galaxy::{compact_oversized_tool_messages, select_active_modules};
use crate::server::{serve, ProxyState};
use crate::telemetry::QuadTelemetry;
use crate::tool_guard::{
    filter_privileged_tool_calls, spotlight_messages, validate_and_check_loops,
};
use serde_json::json;
use std::sync::{Arc, Mutex};
use tokio::io::BufReader;
use tokio::net::TcpListener;

/// Create a proxy with no live hardware, an isolated cache and a disabled NPU.
fn mock_proxy() -> ProxyState {
    ProxyState {
        upstream_chat_url: ParsedUrl::parse("http://127.0.0.1:1/v1/chat/completions").unwrap(),
        upstream_model: "mock".to_string(),
        api_key: String::new(),
        upstream_timeout_s: 5.0,
        max_turn_generations: 8,
        max_turn_transports: 64,
        npu_cfg: NpuConfig {
            enabled: false,
            systemone_url: None,
            cascade_edge_url: None,
            reflex_prefilter_url: None,
            reflex_safe_margin: -0.025,
            reflex_instance_id: "selfforge-35b-prefilter".to_string(),
            reflex_strip_taints: true,
            decision_model: "d3:nano".to_string(),
            edge_model: "d3:edge".to_string(),
            edge_fast_allow_p: 0.05,
            api_key: String::new(),
            timeout_s: 5.0,
            immune_enabled: false,
            verifier_enabled: false,
            max_verifier_retries: 0,
            parallel_immune: false,
            async_verifier_audit: false,
            immune_confidence_threshold: 0.6,
            hijack_tool_prob_threshold: 0.25,
        },
        rolm_cfg: RolmConfig::default(),
        rolm_cache: RolmCache::new(),
        rolm_sem_cache: RolmSemanticCache::new(),
        rolm_dense_url: None,
        rsi_policy: HarnessPolicy::default(),
        soul_md: String::new(),
        tools_md: String::new(),
        immune_cache: ImmuneCache::new(),
        telemetry: QuadTelemetry::new(10),
        hw_probe_url: None,
        hw_cache: Arc::new(Mutex::new(json!({"ok": false}))),
        reflex_instances_url: None,
        reflex_instances_cache: Arc::new(Mutex::new(json!({}))),
        numogram_swarm: Arc::new(Mutex::new(numogram_rsi::swarm::SwarmCoordinator::new(
            "mock-swarm",
            4,
            16,
            numogram_rsi::operator::ModuleMask(numogram_rsi::operator::ModuleMask::TOOL),
        ))),
        sandbox_attestor: None,
        default_sandbox_pubkey: None,
    }
}

mod policy;
mod proxy;
mod routing;
mod stream;

mod lifecycle;
mod numogram;

/// Hand the bound listener to the server. No free-port race or readiness sleep.
async fn start_proxy(state: &ProxyState) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, state.clone()));
    addr
}
