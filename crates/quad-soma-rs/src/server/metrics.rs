//! Prometheus text representation of a telemetry snapshot.
use crate::telemetry::QuadTotals;
use serde_json::Value;
use std::fmt::Write;

pub(super) fn render(totals: &QuadTotals, hw: &Value) -> String {
    let mut text = String::new();
    for (name, key, precision) in [
        ("quad_rtx_util_pct", "rtx_util_pct", 2),
        ("quad_rtx_vram_used_mib", "rtx_vram_used_mib", 0),
        ("quad_igpu_util_pct", "igpu_util_pct", 2),
        ("quad_npu_util_pct", "npu_util_pct", 2),
        ("quad_cpu_util_pct", "cpu_util_pct", 2),
        ("quad_hw_probe_poll_ms", "poll_ms", 3),
    ] {
        let value = hw.get(key).and_then(Value::as_f64).unwrap_or(0.0);
        writeln!(text, "# TYPE {name} gauge\n{name} {value:.precision$}").unwrap();
    }
    let ratio = if totals.rolm_bytes_in > 0 {
        totals.rolm_bytes_out as f64 / totals.rolm_bytes_in as f64
    } else {
        1.0
    };
    writeln!(
        text,
        "# TYPE quad_rolm_traffic_ratio gauge\nquad_rolm_traffic_ratio {ratio:.4}"
    )
    .unwrap();
    for (name, count) in [
        ("quad_turns_total", totals.turns),
        ("quad_immune_scans_total", totals.immune_scans),
        ("quad_immune_cache_hits_total", totals.immune_cache_hits),
        ("quad_cascade_fast_allows_total", totals.cascade_fast_allows),
        ("quad_reflex_fast_allows_total", totals.reflex_fast_allows),
        ("quad_reflex_escalations_total", totals.reflex_escalations),
        ("quad_reflex_taints_stripped_total", totals.reflex_taints_stripped),
        (
            "quad_mcp_schema_poison_blocked_total",
            totals.mcp_schema_poison_blocked,
        ),
        (
            "quad_persistence_writes_blocked_total",
            totals.persistence_writes_blocked,
        ),
        ("quad_injections_blocked_total", totals.injections_blocked),
        ("quad_aborted_gpu_streams_total", totals.aborted_gpu_streams),
        ("quad_constraint_checks_total", totals.constraint_checks),
        ("quad_self_corrections_total", totals.self_corrections),
        ("quad_write_audits_total", totals.write_audits),
        ("quad_write_corrections_total", totals.write_corrections),
        ("quad_speculative_streams_total", totals.speculative_streams),
        ("quad_xml_tool_recoveries_total", totals.xml_tool_recoveries),
        ("quad_grammar_constrained_total", totals.grammar_constrained),
        ("quad_rolm_routed_turns_total", totals.rolm_routed_turns),
        (
            "quad_rolm_routed_messages_total",
            totals.rolm_routed_messages,
        ),
        ("quad_rolm_cache_hits_total", totals.rolm_cache_hits),
        ("quad_rolm_bytes_in_total", totals.rolm_bytes_in),
        ("quad_rolm_bytes_out_total", totals.rolm_bytes_out),
        (
            "quad_rolm_semantic_routes_total",
            totals.rolm_semantic_routes,
        ),
        (
            "quad_rolm_semantic_cache_hits_total",
            totals.rolm_semantic_cache_hits,
        ),
        (
            "quad_rolm_semantic_escalations_total",
            totals.rolm_semantic_escalations,
        ),
        (
            "quad_specagent_trajectories_total",
            totals.specagent_trajectories,
        ),
        (
            "quad_specagent_draft_steps_total",
            totals.specagent_draft_steps,
        ),
        (
            "quad_specagent_accepted_steps_total",
            totals.specagent_accepted_steps,
        ),
        (
            "quad_specagent_held_mutations_total",
            totals.specagent_held_mutations,
        ),
        ("quad_specagent_repairs_total", totals.specagent_repairs),
        (
            "quad_specagent_strong_gpu_calls_total",
            totals.specagent_strong_gpu_calls,
        ),
        (
            "quad_specagent_gpu_calls_saved_total",
            totals.specagent_gpu_calls_saved,
        ),
    ] {
        writeln!(text, "# TYPE {name} counter\n{name} {count}").unwrap();
    }
    text
}
