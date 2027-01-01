//! Process counters and the bounded timeline consumed by the HUD and metrics endpoint.
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Default)]
pub struct QuadTotals {
    pub turns: u64,
    pub immune_scans: u64,
    pub immune_cache_hits: u64,
    pub injections_blocked: u64,
    pub aborted_gpu_streams: u64,
    pub constraint_checks: u64,
    pub self_corrections: u64,
    pub cascade_fast_allows: u64,
    pub write_audits: u64,
    pub write_corrections: u64,
    pub speculative_streams: u64,
    pub xml_tool_recoveries: u64,
    pub grammar_constrained: u64,
    pub rolm_routed_turns: u64,
    pub rolm_cache_hits: u64,
    pub rolm_bytes_in: u64,
    pub rolm_bytes_out: u64,
    pub rolm_semantic_routes: u64,
    pub rolm_semantic_cache_hits: u64,
    pub rolm_semantic_escalations: u64,
    pub specagent_trajectories: u64,
    pub specagent_draft_steps: u64,
    pub specagent_accepted_steps: u64,
    pub specagent_held_mutations: u64,
    pub specagent_repairs: u64,
    pub specagent_gpu_calls_saved: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct QuadTurnEvent {
    pub ts: f64,
    pub kind: String,
    pub latency_ms: f64,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prob: Option<f64>,
}

#[derive(Clone)]
pub struct QuadTelemetry {
    inner: Arc<Mutex<TelemetryInner>>,
}

struct TelemetryInner {
    totals: QuadTotals,
    turns: VecDeque<QuadTurnEvent>,
    maxlen: usize,
}

impl QuadTelemetry {
    pub fn new(maxlen: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(TelemetryInner {
                totals: QuadTotals::default(),
                turns: VecDeque::with_capacity(maxlen),
                maxlen,
            })),
        }
    }

    pub fn inc_turns(&self) {
        self.inner.lock().unwrap().totals.turns += 1;
    }
    pub fn inc_immune_scans(&self) {
        self.inner.lock().unwrap().totals.immune_scans += 1;
    }
    pub fn inc_cache_hits(&self, n: u64) {
        self.inner.lock().unwrap().totals.immune_cache_hits += n;
    }
    pub fn inc_injections_blocked(&self) {
        self.inner.lock().unwrap().totals.injections_blocked += 1;
    }
    pub fn inc_aborted_gpu_streams(&self) {
        self.inner.lock().unwrap().totals.aborted_gpu_streams += 1;
    }
    pub fn inc_constraint_checks(&self) {
        self.inner.lock().unwrap().totals.constraint_checks += 1;
    }
    pub fn inc_self_corrections(&self) {
        self.inner.lock().unwrap().totals.self_corrections += 1;
    }
    pub fn inc_cascade_fast_allows(&self) {
        self.inner.lock().unwrap().totals.cascade_fast_allows += 1;
    }
    pub fn inc_write_audits(&self) {
        self.inner.lock().unwrap().totals.write_audits += 1;
    }
    pub fn inc_write_corrections(&self) {
        self.inner.lock().unwrap().totals.write_corrections += 1;
    }
    pub fn inc_speculative_streams(&self) {
        self.inner.lock().unwrap().totals.speculative_streams += 1;
    }
    pub fn inc_xml_tool_recoveries(&self) {
        self.inner.lock().unwrap().totals.xml_tool_recoveries += 1;
    }
    pub fn inc_grammar_constrained(&self) {
        self.inner.lock().unwrap().totals.grammar_constrained += 1;
    }
    pub fn record_rolm(
        &self,
        routed: u64,
        cache_hits: u64,
        bytes_in: u64,
        bytes_out: u64,
        sem_routes: u64,
        sem_cache_hits: u64,
        sem_escalations: u64,
    ) {
        let mut g = self.inner.lock().unwrap();
        g.totals.rolm_routed_turns += routed;
        g.totals.rolm_cache_hits += cache_hits;
        g.totals.rolm_bytes_in += bytes_in;
        g.totals.rolm_bytes_out += bytes_out;
        g.totals.rolm_semantic_routes += sem_routes;
        g.totals.rolm_semantic_cache_hits += sem_cache_hits;
        g.totals.rolm_semantic_escalations += sem_escalations;
    }
    pub fn record_specagent(
        &self,
        draft_steps: u64,
        accepted_steps: u64,
        held_mutations: u64,
        repairs: u64,
        gpu_calls_saved: u64,
    ) {
        let mut g = self.inner.lock().unwrap();
        g.totals.specagent_trajectories += 1;
        g.totals.specagent_draft_steps += draft_steps;
        g.totals.specagent_accepted_steps += accepted_steps;
        g.totals.specagent_held_mutations += held_mutations;
        g.totals.specagent_repairs += repairs;
        g.totals.specagent_gpu_calls_saved += gpu_calls_saved;
    }

    pub fn push_event(&self, kind: &str, latency_ms: f64, detail: String, prob: Option<f64>) {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let mut g = self.inner.lock().unwrap();
        if g.turns.len() >= g.maxlen {
            g.turns.pop_front();
        }
        g.turns.push_back(QuadTurnEvent {
            ts,
            kind: kind.to_string(),
            latency_ms: (latency_ms * 10.0).round() / 10.0,
            detail,
            prob,
        });
    }

    pub fn snapshot(&self) -> (QuadTotals, Vec<QuadTurnEvent>) {
        let g = self.inner.lock().unwrap();
        (g.totals.clone(), g.turns.iter().cloned().collect())
    }
}
