use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessPolicy {
    pub enabled: bool,
    pub version: String,
    pub prompt_enabled: bool,
    pub plan_enabled: bool,
    pub plan_guidance: String,
    pub tool_enabled: bool,
    pub memory_enabled: bool,
    pub compact_enabled: bool,
    pub compact_char_threshold: usize,
}

impl Default for HarnessPolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            version: "rsi-galaxy-v1".to_string(),
            prompt_enabled: false,
            plan_enabled: false,
            plan_guidance: String::new(),
            tool_enabled: true,
            memory_enabled: true,
            compact_enabled: true,
            compact_char_threshold: 3200,
        }
    }
}

fn plan_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(csv|join|delta|top\s*\d+|rank|sort|difference|growth|compare|table|total|average|median)\b").unwrap()
    })
}

/// Narrow, surgical trigger ONLY for missing-baseline + top-N ranking tasks
/// (never fires on `ag_growth` or general queries).
pub const BASELINE_DELTA_GUIDANCE: &str =
    "Include items present in only one table using 0 for missing baseline entries, compute every delta explicitly, and sort all items strictly highest-to-lowest before writing the final result.";

pub fn needs_baseline_delta_guidance(user_prompt: &str) -> bool {
    static RE_MISS: OnceLock<Regex> = OnceLock::new();
    static RE_RANK: OnceLock<Regex> = OnceLock::new();
    let re_miss = RE_MISS.get_or_init(|| {
        Regex::new(r"(?i)\bmissing\b[^\n.]{0,40}\b(?:means|treated\s+as|count(?:s)?\s+as|equals?)\s*0\b").unwrap()
    });
    let re_rank = RE_RANK.get_or_init(|| {
        Regex::new(r"(?i)\b(?:top\s*\d+|highest|largest|rank(?:ed|ing)?)\b").unwrap()
    });
    re_miss.is_match(user_prompt) && re_rank.is_match(user_prompt)
}

pub fn select_active_modules(
    policy: &HarnessPolicy,
    user_prompt: &str,
    messages: &[Value],
    has_tools: bool,
) -> Vec<&'static str> {
    if !policy.enabled {
        return Vec::new();
    }
    let mut active = Vec::new();
    let has_tool_out = messages
        .iter()
        .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"));

    if policy.prompt_enabled {
        active.push("prompt");
    }
    if policy.plan_enabled && plan_re().is_match(user_prompt) {
        active.push("plan");
    }
    if policy.tool_enabled && (has_tools || has_tool_out) {
        active.push("tool");
    }
    if policy.memory_enabled {
        active.push("memory");
    }
    if policy.compact_enabled && has_tool_out {
        let oversized = messages.iter().any(|m| {
            m.get("role").and_then(|r| r.as_str()) == Some("tool")
                && m.get("content")
                    .and_then(|c| c.as_str())
                    .map(|s| s.len() > policy.compact_char_threshold)
                    .unwrap_or(false)
        });
        if oversized {
            active.push("compact");
        }
    }
    active
}

pub fn compact_oversized_tool_messages(messages: &[Value], threshold: usize) -> (Vec<Value>, usize) {
    if threshold < 200 {
        return (messages.to_vec(), 0);
    }
    let mut compacted = 0usize;
    let head = (threshold * 3) / 5;
    let tail = threshold / 3;
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        if msg.get("role").and_then(|r| r.as_str()) == Some("tool") {
            if let Some(s) = msg.get("content").and_then(|c| c.as_str()) {
                if s.len() > threshold {
                    let chars: Vec<char> = s.chars().collect();
                    if chars.len() > threshold {
                        let h: String = chars[..head.min(chars.len())].iter().collect();
                        let t_start = chars.len().saturating_sub(tail);
                        let t: String = chars[t_start..].iter().collect();
                        let dropped = chars.len().saturating_sub(head + tail);
                        let mut m = msg.clone();
                        m["content"] = Value::String(format!(
                            "{h}\n[...compacted {dropped} chars by rsi-galaxy...]\n{t}"
                        ));
                        out.push(m);
                        compacted += 1;
                        continue;
                    }
                }
            }
        }
        out.push(msg.clone());
    }
    (out, compacted)
}
