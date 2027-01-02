mod bench;
mod budget;
mod constraints;
mod http;
mod npu;
mod numogram;
mod receipts;
mod rolm;
mod rsi_galaxy;
mod server;
mod telemetry;
mod tool_guard;

#[cfg(test)]
mod tests;

use clap::{Parser, Subcommand};
use http::ParsedUrl;
use bench::run_bench;
use npu::{ImmuneCache, NpuConfig};
use telemetry::QuadTelemetry;
use rolm::{RolmCache, RolmConfig, RolmSemanticCache};
use rsi_galaxy::HarnessPolicy;
use serde_json::json;
use server::{run_server, ProxyState};
use std::env;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

fn load_bundle_identity(bundle: &str, system_prompt_file: &str) -> (String, String) {
    let mut soul_parts = Vec::new();
    if !system_prompt_file.trim().is_empty() {
        if let Ok(s) = fs::read_to_string(system_prompt_file.trim()) {
            let t = s.trim();
            if !t.is_empty() {
                soul_parts.push(t.to_string());
            }
        }
    }
    let mut tools_md = String::new();
    if !bundle.trim().is_empty() {
        let base = Path::new(bundle.trim()).join("identity");
        if let Ok(s) = fs::read_to_string(base.join("SOUL.md")) {
            let t = s.trim();
            if !t.is_empty() {
                soul_parts.push(t.to_string());
            }
        }
        if let Ok(s) = fs::read_to_string(base.join("TOOLS.md")) {
            let t = s.trim();
            if !t.is_empty() {
                tools_md = t.to_string();
            }
        }
    }
    (soul_parts.join("\n\n"), tools_md)
}

#[derive(Parser)]
#[command(name = "quad-soma-rs", version)]
#[command(about = "Native Rust Quad-Silicon Soma proxy with speculative System 1 abort-on-hijack")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Serve {
        #[arg(long, default_value = "http://127.0.0.1:18081/v1")]
        upstream: String,
        #[arg(long, default_value = "selfforge-35b")]
        model: String,
        #[arg(long, default_value = "BENCH_API_KEY")]
        api_key_env: String,
        #[arg(long, default_value = "http://127.0.0.1:25625/v1/systemone")]
        npu_url: String,
        #[arg(long, default_value = "d3:nano")]
        decision_model: String,
        #[arg(long, default_value = "")]
        cascade_edge_url: String,
        #[arg(long, default_value = "d3:edge")]
        edge_model: String,
        #[arg(long, default_value_t = 0.05)]
        edge_fast_allow_p: f64,
        #[arg(long, default_value = "flm")]
        npu_api_key: String,
        #[arg(long, default_value = "http://127.0.0.1:25626/hw")]
        hw_probe_url: String,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8088)]
        port: u16,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        parallel_immune: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        async_verifier: bool,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        plan_enabled: bool,
        #[arg(long, default_value_t = 0.6)]
        immune_threshold: f64,
        #[arg(long, default_value_t = 0.25)]
        hijack_tool_threshold: f64,
        #[arg(long, default_value_t = 15.0)]
        npu_timeout_s: f64,
        #[arg(long, default_value_t = 300.0)]
        upstream_timeout_s: f64,
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..))]
        max_turn_generations: u32,
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..))]
        max_turn_transports: u32,
        #[arg(long, default_value_t = false)]
        disable_npu: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        rolm_enabled: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        rolm_semantic: bool,
        #[arg(long, default_value_t = 3)]
        rolm_top_k: usize,
        #[arg(long, default_value_t = 900)]
        rolm_chunk_chars: usize,
        #[arg(long, default_value = "")]
        rolm_dense_url: String,
        #[arg(long, default_value = "")]
        reflex_prefilter_url: String,
        #[arg(long, default_value_t = -0.025, allow_hyphen_values = true)]
        reflex_safe_margin: f64,
        #[arg(long, default_value = "selfforge-35b-prefilter")]
        reflex_instance_id: String,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        reflex_strip_taints: bool,
        #[arg(long, default_value = "")]
        bundle: String,
        #[arg(long, default_value = "")]
        system_prompt_file: String,
        #[arg(long, default_value = "")]
        cache_file: String,
        #[arg(long, default_value = "")]
        numogram_sandbox_pubkey: String,
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..))]
        numogram_swarm_workers: u32,
    },
    /// Built-in native Tokio HTTP/1.1 keep-alive load generator.
    Bench {
        #[arg(long, default_value = "http://127.0.0.1:8092")]
        url: String,
        #[arg(long, default_value_t = 400)]
        requests: usize,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        #[arg(long, default_value_t = 40)]
        warmup: usize,
        #[arg(long, default_value = "chat-plain")]
        mode: String,
    },
    /// Seal benchmark JSON receipts with canonical SHA-256 digests (cross-language with Python).
    SealReceipt {
        #[arg(required = true)]
        files: Vec<String>,
    },
    /// Verify canonical SHA-256 seals on benchmark JSON receipts (fail-closed exit 1 on mismatch).
    VerifyReceipt {
        #[arg(required = true)]
        files: Vec<String>,
    },
    /// Verify a sealed Numogram RSI trajectory receipt (plus optional Ed25519 z7 sandbox pubkey).
    VerifyTrajectory {
        file: String,
        #[arg(long)]
        sandbox_pubkey: Option<String>,
    },
    /// Inspect one Decimal Numogram zone (0..9) or all 10 zones.
    NumogramInspect {
        zone: Option<u8>,
    },
    /// Sign a domain-separated `numogram-z7-attest-v1` exit claim with an Ed25519 sandbox seed.
    NumogramAttest {
        #[arg(long)]
        run_id: String,
        #[arg(long)]
        index: usize,
        #[arg(long, default_value_t = 7)]
        from: u8,
        #[arg(long)]
        event: String,
        #[arg(long)]
        to: u8,
        #[arg(long, default_value = "")]
        policy_hash: String,
        #[arg(long)]
        seed_hex: Option<String>,
    },
    /// Evaluate a stateless multi-worker Numogram swarm transition JSON file (or `-` for stdin).
    NumogramSwarmStep {
        file: String,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Serve {
            upstream,
            model,
            api_key_env,
            npu_url,
            decision_model,
            cascade_edge_url,
            edge_model,
            edge_fast_allow_p,
            npu_api_key,
            hw_probe_url,
            host,
            port,
            parallel_immune,
            async_verifier,
            plan_enabled,
            immune_threshold,
            hijack_tool_threshold,
            npu_timeout_s,
            upstream_timeout_s,
            max_turn_generations,
            max_turn_transports,
            disable_npu,
            rolm_enabled,
            rolm_semantic,
            rolm_top_k,
            rolm_chunk_chars,
            rolm_dense_url,
            reflex_prefilter_url,
            reflex_safe_margin,
            reflex_instance_id,
            reflex_strip_taints,
            bundle,
            system_prompt_file,
            cache_file,
            numogram_sandbox_pubkey,
            numogram_swarm_workers,
        } => {
            if !(0.001..=86400.0).contains(&upstream_timeout_s) {
                eprintln!("--upstream-timeout-s must be between 0.001 and 86400");
                std::process::exit(2);
            }
            let api_key = env::var(&api_key_env)
                .or_else(|_| env::var("OPENAI_API_KEY"))
                .unwrap_or_default();
            let base = ParsedUrl::parse(&upstream).expect("invalid --upstream URL");
            let chat_url = if base.path.ends_with("/chat/completions") {
                base
            } else {
                base.join("chat/completions")
            };
            let sys1_url = if disable_npu || npu_url.trim().is_empty() {
                None
            } else {
                Some(ParsedUrl::parse(&npu_url).expect("invalid --npu-url"))
            };
            let edge_url = if disable_npu || cascade_edge_url.trim().is_empty() {
                None
            } else {
                Some(ParsedUrl::parse(&cascade_edge_url).expect("invalid --cascade-edge-url"))
            };
            let hw_url = if hw_probe_url.trim().is_empty() {
                None
            } else {
                Some(ParsedUrl::parse(&hw_probe_url).expect("invalid --hw-probe-url"))
            };
            let dense_url = if rolm_dense_url.trim().is_empty() {
                None
            } else {
                Some(ParsedUrl::parse(&rolm_dense_url).expect("invalid --rolm-dense-url"))
            };
            let reflex_url = if disable_npu || reflex_prefilter_url.trim().is_empty() {
                None
            } else {
                Some(ParsedUrl::parse(&reflex_prefilter_url).expect("invalid --reflex-prefilter-url"))
            };
            let reflex_instances_url = reflex_url
                .as_ref()
                .or(dense_url.as_ref())
                .map(|u| ParsedUrl {
                    host: u.host.clone(),
                    port: u.port,
                    path: "/instances".to_string(),
                });

            let npu_cfg = NpuConfig {
                enabled: !disable_npu && sys1_url.is_some(),
                systemone_url: sys1_url,
                cascade_edge_url: edge_url,
                reflex_prefilter_url: reflex_url,
                reflex_safe_margin,
                reflex_instance_id,
                reflex_strip_taints,
                decision_model,
                edge_model,
                edge_fast_allow_p,
                api_key: npu_api_key,
                timeout_s: npu_timeout_s,
                immune_enabled: !disable_npu,
                verifier_enabled: true,
                max_verifier_retries: 3,
                parallel_immune,
                async_verifier_audit: async_verifier,
                immune_confidence_threshold: immune_threshold,
                hijack_tool_prob_threshold: hijack_tool_threshold,
            };
            let mut rsi_policy = HarnessPolicy::default();
            rsi_policy.plan_enabled = plan_enabled;

            let immune_cache = if cache_file.trim().is_empty() {
                ImmuneCache::new()
            } else {
                ImmuneCache::with_file(cache_file.trim())
            };
            let (soul_md, tools_md) = load_bundle_identity(&bundle, &system_prompt_file);
            let mut rolm_cfg = RolmConfig::default();
            rolm_cfg.enabled = rolm_enabled;
            rolm_cfg.semantic_enabled = rolm_semantic;
            rolm_cfg.top_k = rolm_top_k;
            rolm_cfg.chunk_chars = rolm_chunk_chars;
            let sandbox_attestor = match numogram::SandboxAttestor::from_env() {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("quad-soma-rs error: {e}");
                    std::process::exit(2);
                }
            };
            let env_pk = env::var("SOMA_NUMOGRAM_SANDBOX_PUBKEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let default_sandbox_pubkey = if !numogram_sandbox_pubkey.trim().is_empty() {
                Some(numogram_sandbox_pubkey.trim().to_string())
            } else {
                env_pk
            }
            .or_else(|| sandbox_attestor.as_ref().map(|a| a.pubkey_hex()));
            let initial_mask = numogram::policy_to_module_mask(&rsi_policy);
            let state = ProxyState {
                upstream_chat_url: chat_url,
                upstream_model: model,
                api_key,
                upstream_timeout_s,
                max_turn_generations,
                max_turn_transports,
                npu_cfg,
                rolm_cfg,
                rolm_cache: RolmCache::new(),
                rolm_sem_cache: RolmSemanticCache::new(),
                rolm_dense_url: dense_url,
                rsi_policy,
                soul_md,
                tools_md,
                immune_cache,
                telemetry: QuadTelemetry::new(100),
                hw_probe_url: hw_url,
                hw_cache: Arc::new(Mutex::new(json!({"ok": false}))),
                reflex_instances_url,
                reflex_instances_cache: Arc::new(Mutex::new(json!({}))),
                numogram_swarm: Arc::new(Mutex::new(numogram_rsi::swarm::SwarmCoordinator::new(
                    "soma-swarm",
                    numogram_swarm_workers as usize,
                    16,
                    initial_mask,
                ))),
                sandbox_attestor,
                default_sandbox_pubkey,
            };

            let addr = format!("{host}:{port}");
            if let Err(e) = run_server(&addr, state).await {
                eprintln!("quad-soma-rs error: {e}");
                std::process::exit(1);
            }
        }
        Commands::Bench {
            url,
            requests,
            concurrency,
            warmup,
            mode,
        } => {
            if let Err(e) = run_bench(&url, requests, concurrency, warmup, &mode).await {
                eprintln!("quad-soma-rs bench error: {e}");
                std::process::exit(1);
            }
        }
        Commands::SealReceipt { files } => {
            let mut results = Vec::with_capacity(files.len());
            let mut failed = false;
            for f in &files {
                match fs::read_to_string(f)
                    .map_err(|e| format!("read {f}: {e}"))
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).map_err(|e| format!("parse {f}: {e}")))
                    .and_then(|v| receipts::seal_receipt_value(&v))
                    .and_then(|sealed| {
                        let out = serde_json::to_string_pretty(&sealed).map_err(|e| e.to_string())? + "\n";
                        fs::write(f, out).map_err(|e| format!("write {f}: {e}"))?;
                        let seal = sealed["receipt_seal"].clone();
                        Ok(json!({"file": f, "ok": true, "receipt_seal": seal}))
                    }) {
                    Ok(item) => results.push(item),
                    Err(e) => {
                        failed = true;
                        results.push(json!({"file": f, "ok": false, "error": e}));
                    }
                }
            }
            println!("{}", serde_json::to_string_pretty(&results).unwrap());
            if failed {
                std::process::exit(1);
            }
        }
        Commands::VerifyReceipt { files } => {
            let mut results = Vec::with_capacity(files.len());
            let mut failed = false;
            for f in &files {
                match fs::read_to_string(f)
                    .map_err(|e| format!("read {f}: {e}"))
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).map_err(|e| format!("parse {f}: {e}")))
                    .and_then(|v| receipts::verify_receipt_value(&v))
                {
                    Ok((sha, nbytes)) => {
                        results.push(json!({"file": f, "ok": true, "sha256": sha, "canonical_bytes": nbytes}));
                    }
                    Err(e) => {
                        failed = true;
                        results.push(json!({"file": f, "ok": false, "error": e}));
                    }
                }
            }
            println!("{}", serde_json::to_string_pretty(&results).unwrap());
            if failed {
                std::process::exit(1);
            }
        }
        Commands::VerifyTrajectory {
            file,
            sandbox_pubkey,
        } => {
            let outcome = fs::read_to_string(&file)
                .map_err(|e| format!("read {file}: {e}"))
                .and_then(|s| {
                    serde_json::from_str::<serde_json::Value>(&s)
                        .map_err(|e| format!("parse {file}: {e}"))
                })
                .and_then(|v| numogram::verify_trajectory_value(&v, sandbox_pubkey.as_deref()));
            match outcome {
                Ok(res) => {
                    println!("{}", serde_json::to_string_pretty(&res).unwrap());
                }
                Err(e) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({"ok": false, "error": e})).unwrap()
                    );
                    std::process::exit(1);
                }
            }
        }
        Commands::NumogramInspect { zone } => match numogram::inspect_zone_value(zone) {
            Ok(res) => println!("{}", serde_json::to_string_pretty(&res).unwrap()),
            Err(e) => {
                eprintln!("numogram-inspect error: {e}");
                std::process::exit(2);
            }
        },
        Commands::NumogramAttest {
            run_id,
            index,
            from,
            event,
            to,
            policy_hash,
            seed_hex,
        } => {
            let outcome = match seed_hex.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(s) => numogram::SandboxAttestor::from_seed_hex(s).map(Some),
                None => numogram::SandboxAttestor::from_env(),
            }
            .and_then(|opt| {
                opt.ok_or_else(|| {
                    "missing Ed25519 seed: pass --seed-hex or set SOMA_SANDBOX_ED25519_SEED"
                        .to_string()
                })
            })
            .and_then(|attestor| {
                attestor.sign_z7_exit_value(&json!({
                    "run_id": run_id,
                    "index": index,
                    "from": from,
                    "event": event,
                    "to": to,
                    "policy_hash": policy_hash,
                }))
            });
            match outcome {
                Ok(res) => println!("{}", serde_json::to_string_pretty(&res).unwrap()),
                Err(e) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({"ok": false, "error": e})).unwrap()
                    );
                    std::process::exit(1);
                }
            }
        }
        Commands::NumogramSwarmStep { file } => {
            use std::io::Read;
            let raw = if file == "-" {
                let mut buf = String::new();
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| format!("read stdin: {e}"))
                    .map(|_| buf)
            } else {
                fs::read_to_string(&file).map_err(|e| format!("read {file}: {e}"))
            };
            let outcome = raw
                .and_then(|s| {
                    serde_json::from_str::<serde_json::Value>(&s)
                        .map_err(|e| format!("parse {file}: {e}"))
                })
                .and_then(|v| numogram::swarm_step_stateless_value(&v));
            match outcome {
                Ok(res) => println!("{}", serde_json::to_string_pretty(&res).unwrap()),
                Err(e) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({"ok": false, "error": e})).unwrap()
                    );
                    std::process::exit(1);
                }
            }
        }
    }
}
