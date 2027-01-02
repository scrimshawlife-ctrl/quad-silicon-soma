//! ROLM ("Read Once, Loop Many", arXiv:2612.46794) Context-Expert Router.
//!
//! Treats overlapping line-aligned chunks of oversized tool outputs as experts
//! of a training-free, calibration-free Mixture-of-Experts context layer:
//!   - Read Once: chunk, compute document IDF, and L2-normalize chunk vectors
//!     once on first sight, cached in memory by BLAKE3 content hash.
//!   - Loop Many: on every subsequent turn, score middle chunk experts with one
//!     query-conditioned dot product (plus exact rare-token match bonus) and
//!     route only head + tail anchors + top-K relevant middle experts.

use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// The router only needs candidate positions and escalation, never HTTP or NPU configuration.
pub trait SemanticRanker {
    fn enabled(&self) -> bool;
    fn cache_namespace(&self) -> String;
    fn max_candidates(&self, default: usize) -> usize {
        default
    }
    async fn rank(&self, query: &str, snippets: &[String]) -> Result<(Vec<usize>, bool), String>;
}

const MAX_ROLM_CACHE_ENTRIES: usize = 256;
const MAX_QUERY_CONTEXT_CHARS: usize = 1200;
const BOILERPLATE_DF_RATIO: f32 = 0.65;
const BOILERPLATE_IDF: f32 = 0.05;

#[derive(Debug, Clone)]
pub struct RolmConfig {
    pub enabled: bool,
    pub semantic_enabled: bool,
    pub lexical_fast_path_threshold: f32,
    pub semantic_candidates: usize,
    pub threshold_chars: usize,
    pub code_threshold_chars: usize,
    pub chunk_chars: usize,
    pub overlap_chars: usize,
    pub top_k: usize,
    pub max_chunks: usize,
}

impl Default for RolmConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            semantic_enabled: true,
            lexical_fast_path_threshold: 0.45,
            semantic_candidates: 6,
            threshold_chars: 3200,
            code_threshold_chars: 12000,
            chunk_chars: 900,
            overlap_chars: 120,
            top_k: 3,
            max_chunks: 96,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RolmChunk {
    #[allow(dead_code)]
    pub index: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub text_lower: String,
    /// L2-normalized TF-IDF weights (precomputed once on read).
    pub weights: HashMap<String, f32>,
    /// Mean IDF of top-12 non-boilerplate terms (surfaces rare anomalies!).
    pub salience: f32,
    /// Local sliding-window Z-score of `salience` (Phase-Attn X9-Drift cure).
    pub salience_z: f32,
    /// Compact highest-IDF snippet (<= 450 chars) for XDNA2 System 1 reranking.
    pub salient_snippet: String,
}

#[derive(Debug, Clone)]
pub struct RolmDoc {
    pub hash: [u8; 32],
    pub chunks: Vec<RolmChunk>,
    pub idf: HashMap<String, f32>,
    #[allow(dead_code)]
    pub total_chars: usize,
}

#[derive(Clone)]
pub struct RolmSemanticCache {
    inner: Arc<Mutex<HashMap<[u8; 32], Vec<usize>>>>,
}

impl RolmSemanticCache {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn make_key(namespace: &str, user_prompt: &str, doc_hash: &[u8; 32], candidates: &[usize]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&(namespace.len() as u64).to_le_bytes());
        h.update(namespace.as_bytes());
        h.update(user_prompt.as_bytes());
        h.update(&[0u8]);
        h.update(doc_hash);
        for &c in candidates {
            h.update(&(c as u32).to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    pub fn get(&self, key: &[u8; 32]) -> Option<Vec<usize>> {
        self.inner.lock().unwrap().get(key).cloned()
    }

    pub fn insert(&self, key: [u8; 32], val: Vec<usize>) {
        let mut g = self.inner.lock().unwrap();
        if g.len() >= MAX_ROLM_CACHE_ENTRIES {
            g.clear();
        }
        g.insert(key, val);
    }
}

#[derive(Clone)]
pub struct RolmCache {
    inner: Arc<Mutex<HashMap<[u8; 32], Arc<RolmDoc>>>>,
}

impl RolmCache {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn get_or_index(&self, content: &str, cfg: &RolmConfig) -> (Arc<RolmDoc>, bool) {
        let key = document_key(content, cfg);
        {
            let g = self.inner.lock().unwrap();
            if let Some(doc) = g.get(&key) {
                return (Arc::clone(doc), true);
            }
        }
        let doc = Arc::new(build_index(content, cfg, key));
        {
            let mut g = self.inner.lock().unwrap();
            if g.len() >= MAX_ROLM_CACHE_ENTRIES {
                g.clear();
            }
            g.insert(key, Arc::clone(&doc));
        }
        (doc, false)
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().len()
    }
}

pub struct RolmRouteResult {
    pub messages: Vec<Value>,
    pub routed_count: usize,
    pub cache_hits: usize,
    pub bytes_in: usize,
    pub bytes_out: usize,
    pub semantic_routes: usize,
    pub semantic_cache_hits: usize,
    pub semantic_escalations: usize,
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "into"
            | "your"
            | "only"
            | "read"
            | "file"
            | "report"
            | "values"
            | "what"
            | "when"
            | "where"
            | "which"
            | "return"
            | "write"
    )
}

pub fn tokenize_weighted(text: &str) -> HashMap<String, f32> {
    let mut tf: HashMap<String, f32> = HashMap::new();
    let mut cur = String::new();

    let flush = |tok: &str, map: &mut HashMap<String, f32>| {
        if tok.len() < 2 || is_stopword(tok) {
            return;
        }
        let is_ident = tok.contains('_')
            || tok.bytes().any(|b| b.is_ascii_digit())
            || tok.len() >= 8;
        let w = if is_ident { 2.0 } else { 1.0 };
        *map.entry(tok.to_string()).or_insert(0.0) += w;
        if tok.contains('_') {
            for sub in tok.split('_') {
                if sub.len() >= 2 && !is_stopword(sub) {
                    *map.entry(sub.to_string()).or_insert(0.0) += 1.0;
                }
            }
        }
    };

    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            cur.push((b as char).to_ascii_lowercase());
        } else if !cur.is_empty() {
            flush(&cur, &mut tf);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        flush(&cur, &mut tf);
    }
    tf
}

fn split_overlapping_spans(content: &str, chunk_chars: usize, overlap_chars: usize, max_chunks: usize) -> Vec<(usize, usize)> {
    let total_bytes = content.len();
    if total_bytes == 0 {
        return Vec::new();
    }
    let max_c = max_chunks.max(3);
    let min_chunk_for_cap = (content.chars().count() + max_c - 1) / max_c;
    let target = chunk_chars.max(200).max(min_chunk_for_cap);
    let overlap = overlap_chars.min(target / 3);

    // Collect line byte spans (preserving exact byte offsets into `content`).
    let mut lines: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for (idx, b) in content.bytes().enumerate() {
        if b == b'\n' {
            lines.push((start, idx + 1));
            start = idx + 1;
        }
    }
    if start < total_bytes {
        lines.push((start, total_bytes));
    }

    // If single very long line (no newlines) or very few giant lines, fall back to char-boundary slicing.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    if lines.len() <= 2 && content.chars().count() > target {
        let chars: Vec<(usize, char)> = content.char_indices().collect();
        let step = (target.saturating_sub(overlap)).max(1);
        let mut i = 0usize;
        while i < chars.len() && spans.len() < max_c {
            let s_byte = chars[i].0;
            let end_i = (i + target).min(chars.len());
            let e_byte = if end_i == chars.len() {
                total_bytes
            } else {
                chars[end_i].0
            };
            spans.push((s_byte, e_byte));
            if end_i == chars.len() {
                break;
            }
            i += step;
        }
        return spans;
    }

    let mut li = 0usize;
    while li < lines.len() && spans.len() < max_c {
        let chunk_start = lines[li].0;
        let mut chunk_end = lines[li].1;
        let mut lj = li + 1;
        let mut cur_len = content[chunk_start..chunk_end].chars().count();
        while lj < lines.len() {
            let next_len = content[lines[lj].0..lines[lj].1].chars().count();
            if cur_len > 0 && cur_len + next_len > target {
                break;
            }
            chunk_end = lines[lj].1;
            cur_len += next_len;
            lj += 1;
        }
        // If we hit max_chunks, fold the remaining tail into the final chunk.
        if spans.len() + 1 == max_c && lj < lines.len() {
            chunk_end = total_bytes;
            spans.push((chunk_start, chunk_end));
            break;
        }
        spans.push((chunk_start, chunk_end));
        if lj >= lines.len() {
            break;
        }
        // Rewind by overlap_chars (at least 1 line forward guaranteed).
        let mut back_len = 0usize;
        let mut next_li = lj;
        while next_li > li + 1 {
            let prev = next_li - 1;
            let plen = content[lines[prev].0..lines[prev].1].chars().count();
            if back_len + plen > overlap {
                break;
            }
            back_len += plen;
            next_li = prev;
        }
        li = next_li;
    }
    spans
}

fn document_key(content: &str, cfg: &RolmConfig) -> [u8; 32] {
    // Candidate indices are only meaningful for one chunk layout.
    let mut hash = blake3::Hasher::new();
    for size in [cfg.chunk_chars, cfg.overlap_chars, cfg.max_chunks] {
        hash.update(&(size as u64).to_le_bytes());
    }
    hash.update(content.as_bytes());
    *hash.finalize().as_bytes()
}

#[cfg(test)]
pub fn index_document(content: &str, cfg: &RolmConfig) -> RolmDoc {
    build_index(content, cfg, document_key(content, cfg))
}

fn build_index(content: &str, cfg: &RolmConfig, hash: [u8; 32]) -> RolmDoc {
    let spans = split_overlapping_spans(content, cfg.chunk_chars, cfg.overlap_chars, cfg.max_chunks);
    let n_chunks = spans.len();
    let mut raw_tfs: Vec<HashMap<String, f32>> = Vec::with_capacity(n_chunks);
    let mut df: HashMap<String, usize> = HashMap::new();

    for &(s, e) in &spans {
        let tf = tokenize_weighted(&content[s..e]);
        for k in tf.keys() {
            *df.entry(k.clone()).or_insert(0) += 1;
        }
        raw_tfs.push(tf);
    }

    let n_f = n_chunks as f32;
    let mut idf: HashMap<String, f32> = HashMap::with_capacity(df.len());
    for (term, count) in df {
        let ratio = if n_chunks > 0 { count as f32 / n_f } else { 0.0 };
        let val = if n_chunks >= 4 && ratio > BOILERPLATE_DF_RATIO {
            BOILERPLATE_IDF
        } else {
            ((n_f + 1.0) / (count as f32 + 1.0)).ln() + 1.0
        };
        idf.insert(term, val);
    }

    let mut chunks = Vec::with_capacity(n_chunks);
    for (idx, ((s, e), tf)) in spans.into_iter().zip(raw_tfs.into_iter()).enumerate() {
        let text = content[s..e].to_string();
        let text_lower = text.to_ascii_lowercase();
        let mut weights: HashMap<String, f32> = HashMap::with_capacity(tf.len());
        let mut sq_sum = 0.0f32;
        let mut rare_idfs: Vec<f32> = Vec::new();
        for (term, t_w) in tf {
            let idf_w = idf.get(&term).copied().unwrap_or(1.0);
            if idf_w > BOILERPLATE_IDF + 0.05 {
                rare_idfs.push(idf_w);
            }
            let w = (1.0 + t_w.ln()) * idf_w;
            sq_sum += w * w;
            weights.insert(term, w);
        }
        rare_idfs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let salience = if rare_idfs.is_empty() {
            0.0
        } else {
            let take_n = rare_idfs.len().min(12);
            rare_idfs[..take_n].iter().sum::<f32>() / take_n as f32
        };
        let norm = sq_sum.sqrt();
        if norm > 0.0 {
            let inv = 1.0 / norm;
            for v in weights.values_mut() {
                *v *= inv;
            }
        }
        let salient_snippet = build_salient_snippet(&text, &idf, 360);
        chunks.push(RolmChunk {
            index: idx,
            byte_start: s,
            byte_end: e,
            text,
            text_lower,
            weights,
            salience,
            salience_z: 0.0,
            salient_snippet,
        });
    }

    // Phase-Attn-inspired Local Sliding Z-Score normalization (X9-Drift cure):
    // normalize each chunk's raw salience against its ±4 local neighborhood
    // (excluding itself when >= 2 neighbors exist so sharp spikes stand out).
    let raw_sals: Vec<f32> = chunks.iter().map(|c| c.salience).collect();
    for i in 0..chunks.len() {
        let lo = i.saturating_sub(4);
        let hi = (i + 4).min(chunks.len() - 1);
        let mut vals: Vec<f32> = Vec::with_capacity(9);
        for (j, &sv) in raw_sals.iter().enumerate().take(hi + 1).skip(lo) {
            if j != i {
                vals.push(sv);
            }
        }
        if vals.len() < 2 {
            vals.clear();
            vals.extend_from_slice(&raw_sals[lo..=hi]);
        }
        let m = vals.len() as f32;
        let mean = if m > 0.0 {
            vals.iter().sum::<f32>() / m
        } else {
            0.0
        };
        let var = if m > 0.0 {
            vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / m
        } else {
            0.0
        };
        let std = var.sqrt().max(0.05);
        chunks[i].salience_z = ((raw_sals[i] - mean) / std).max(0.0);
    }

    RolmDoc {
        hash,
        chunks,
        idf,
        total_chars: content.chars().count(),
    }
}

fn build_salient_snippet(text: &str, idf: &HashMap<String, f32>, max_chars: usize) -> String {
    let mut scored_lines: Vec<(usize, f32, &str)> = Vec::new();
    for (li, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let tf = tokenize_weighted(t);
        let mut sc = 0.0f32;
        let mut cnt = 0usize;
        for term in tf.keys() {
            let w = idf.get(term).copied().unwrap_or(0.0);
            if w > BOILERPLATE_IDF + 0.05 {
                sc += w;
                cnt += 1;
            }
        }
        let avg = if cnt > 0 { sc } else { 0.0 };
        scored_lines.push((li, avg, t));
    }
    if scored_lines.is_empty() {
        return text.chars().take(max_chars).collect();
    }
    scored_lines.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let has_salient = scored_lines.first().map(|x| x.1 > 0.0).unwrap_or(false);
    // Keep highest-IDF signal lines FIRST (within <= 360 chars / < 120 WordPiece tokens)
    // and omit pure-boilerplate lines when salient lines exist so 128-token dense encoders
    // never truncate rare diagnostic lines behind repetitive log timestamps.
    let mut picked: Vec<&str> = Vec::new();
    let mut used = 0usize;
    for (_li, sc, ln) in scored_lines {
        if has_salient && sc <= 0.0 {
            continue;
        }
        if used >= max_chars {
            break;
        }
        let len = ln.chars().count() + 1;
        if used > 0 && used + len > max_chars {
            continue;
        }
        picked.push(ln);
        used += len;
    }
    let out = picked.join("\n");
    out.chars().take(max_chars).collect()
}

fn is_code_file_path(path: &str) -> bool {
    let low = path.trim().to_ascii_lowercase();
    [".py", ".rs", ".c", ".h", ".cc", ".cpp", ".js", ".ts", ".tsx", ".go", ".java"]
        .iter()
        .any(|ext| low.ends_with(ext))
}

fn collect_tool_call_paths(messages: &[Value]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for m in messages {
        if m.get("role").and_then(|r| r.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if id.is_empty() {
                continue;
            }
            let args_raw = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("");
            if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(args_raw) {
                if let Some(p) = obj.get("path").and_then(|v| v.as_str()) {
                    map.insert(id.to_string(), p.to_string());
                }
            }
        }
    }
    map
}

fn build_loop_query(user_prompt: &str, messages: &[Value]) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !user_prompt.trim().is_empty() {
        parts.push(user_prompt.trim().to_string());
    }
    // Include recent short assistant thoughts/args and short tool outputs
    // (e.g. pointer files or test failure traces) so the query tracks multi-hop loops.
    let mut extra: Vec<String> = Vec::new();
    for m in messages.iter().rev() {
        if extra.len() >= 4 {
            break;
        }
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "tool" {
            if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
                let len = c.chars().count();
                if len > 0 && len <= MAX_QUERY_CONTEXT_CHARS {
                    extra.push(c.to_string());
                }
            }
        } else if role == "assistant" {
            if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
                let t = c.trim();
                if !t.is_empty() && t.chars().count() <= MAX_QUERY_CONTEXT_CHARS {
                    extra.push(t.to_string());
                }
            }
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(a) = tc.get("function").and_then(|f| f.get("arguments")).and_then(|v| v.as_str()) {
                        if a.len() <= 400 {
                            extra.push(a.to_string());
                        }
                    }
                }
            }
        }
    }
    extra.reverse();
    parts.extend(extra);
    parts.join("\n")
}

pub fn score_middle_chunks(doc: &RolmDoc, query_tf: &HashMap<String, f32>) -> (Vec<(usize, f32)>, f32) {
    let n = doc.chunks.len();
    if n <= 2 {
        return (Vec::new(), 0.0);
    }
    let last = n - 1;
    let mut q_norm_sq = 0.0f32;
    for &v in query_tf.values() {
        q_norm_sq += v * v;
    }
    let q_inv = if q_norm_sq > 0.0 { 1.0 / q_norm_sq.sqrt() } else { 0.0 };

    let rare_terms: Vec<&str> = query_tf
        .keys()
        .filter(|t| t.len() >= 5 && doc.idf.get(*t).copied().unwrap_or(1.0) >= 1.2)
        .map(String::as_str)
        .collect();

    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n.saturating_sub(2));
    let mut max_score = 0.0f32;
    for idx in 1..last {
        let ch = &doc.chunks[idx];
        let mut score = 0.0f32;
        if q_inv > 0.0 {
            for (term, &q_w) in query_tf {
                if let Some(&c_w) = ch.weights.get(term) {
                    score += (q_w * q_inv) * c_w;
                }
            }
        }
        for &rt in &rare_terms {
            if ch.text_lower.contains(rt) {
                score += 0.5;
            }
        }
        if score > max_score {
            max_score = score;
        }
        scored.push((idx, score));
    }
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    (scored, max_score)
}

fn effective_salience(ch: &RolmChunk) -> f32 {
    ch.salience + 0.35 * ch.salience_z
}

pub fn top_salient_middle_candidates(
    doc: &RolmDoc,
    lex_scored: &[(usize, f32)],
    max_candidates: usize,
) -> Vec<usize> {
    let mut cands: Vec<usize> = Vec::with_capacity(max_candidates);
    // Guarantee at least half the candidate budget goes to highest effective salience
    // (raw rare-term IDF + local sliding Z-score) so neither filename-word collisions
    // nor noisy early-section headers can crowd out quiet late-section anomalies.
    let mut by_sal: Vec<(usize, f32)> = (1..doc.chunks.len().saturating_sub(1))
        .map(|i| (i, effective_salience(&doc.chunks[i])))
        .collect();
    by_sal.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let sal_quota = (max_candidates + 1) / 2;
    for &(idx, _) in by_sal.iter().take(sal_quota) {
        if !cands.contains(&idx) {
            cands.push(idx);
        }
    }
    // Fill remaining slots with top non-zero lexical matches first.
    for &(idx, sc) in lex_scored {
        if cands.len() >= max_candidates {
            break;
        }
        if sc > 0.0 && !cands.contains(&idx) {
            cands.push(idx);
        }
    }
    // If lexical matches didn't fill the budget, backfill with next highest-salience chunks.
    for (idx, _) in by_sal {
        if cands.len() >= max_candidates {
            break;
        }
        if !cands.contains(&idx) {
            cands.push(idx);
        }
    }
    cands
}

fn line_is_salient(line: &str, idf: &HashMap<String, f32>) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    tokenize_weighted(t)
        .keys()
        .any(|term| idf.get(term).copied().unwrap_or(0.0) > BOILERPLATE_IDF + 0.5)
}

fn expand_mid_block_continuations(doc: &RolmDoc, selected: &mut HashSet<usize>) {
    let n = doc.chunks.len();
    if n <= 3 {
        return;
    }
    let snapshot: Vec<usize> = selected.iter().copied().collect();
    for idx in snapshot {
        if idx == 0 || idx >= n - 1 {
            continue;
        }
        let lines: Vec<&str> = doc.chunks[idx]
            .text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .collect();
        if let Some(&first_ln) = lines.first() {
            if idx > 1 && line_is_salient(first_ln, &doc.idf) {
                selected.insert(idx - 1);
            }
        }
        if let Some(&last_ln) = lines.last() {
            if idx + 1 < n - 1 && line_is_salient(last_ln, &doc.idf) {
                selected.insert(idx + 1);
            }
        }
    }
}

fn assemble_selected_chunks(doc: &RolmDoc, mut selected: HashSet<usize>) -> String {
    let n = doc.chunks.len();
    if n <= 2 {
        return doc.chunks.iter().map(|c| c.text.as_str()).collect::<String>();
    }
    expand_mid_block_continuations(doc, &mut selected);
    selected.insert(0);
    selected.insert(n - 1);
    let mut indices: Vec<usize> = selected.into_iter().collect();
    indices.sort_unstable();

    let mut out = String::new();
    let mut prev_idx: Option<usize> = None;
    let mut prev_end_byte = 0usize;
    for idx in indices {
        let ch = &doc.chunks[idx];
        if let Some(p) = prev_idx {
            if idx > p + 1 {
                let skipped_chunks = idx - p - 1;
                let skipped_chars = ch.byte_start.saturating_sub(prev_end_byte);
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&format!(
                    "[...ROLM skipped {skipped_chars} chars ({skipped_chunks} low-weight experts)...]\n"
                ));
                out.push_str(&ch.text);
                prev_end_byte = ch.byte_end;
                prev_idx = Some(idx);
                continue;
            }
            if ch.byte_start < prev_end_byte && ch.byte_end > prev_end_byte {
                let rel = prev_end_byte - ch.byte_start;
                if ch.text.is_char_boundary(rel) {
                    out.push_str(&ch.text[rel..]);
                } else {
                    out.push_str(&ch.text);
                }
            } else if ch.byte_end > prev_end_byte {
                out.push_str(&ch.text);
            }
        } else {
            out.push_str(&ch.text);
        }
        prev_end_byte = ch.byte_end.max(prev_end_byte);
        prev_idx = Some(idx);
    }
    out
}

fn route_single_doc(doc: &RolmDoc, query_tf: &HashMap<String, f32>, top_k: usize) -> String {
    let n = doc.chunks.len();
    if n <= 2 {
        return doc.chunks.iter().map(|c| c.text.as_str()).collect::<String>();
    }
    let (scored, _) = score_middle_chunks(doc, query_tf);
    let mut selected: HashSet<usize> = HashSet::new();
    let mut picked = 0usize;
    for &(idx, sc) in &scored {
        if picked >= top_k {
            break;
        }
        if sc > 0.0 || picked == 0 {
            selected.insert(idx);
            picked += 1;
        }
    }
    assemble_selected_chunks(doc, selected)
}

#[allow(dead_code)]
pub fn route_messages(
    cache: &RolmCache,
    cfg: &RolmConfig,
    messages: &[Value],
    user_prompt: &str,
    has_write_tool: bool,
) -> RolmRouteResult {
    if !cfg.enabled {
        return RolmRouteResult {
            messages: messages.to_vec(),
            routed_count: 0,
            cache_hits: 0,
            bytes_in: 0,
            bytes_out: 0,
            semantic_routes: 0,
            semantic_cache_hits: 0,
            semantic_escalations: 0,
        };
    }

    let id_to_path = collect_tool_call_paths(messages);
    let query_text = build_loop_query(user_prompt, messages);
    let query_tf = tokenize_weighted(&query_text);

    let mut out = Vec::with_capacity(messages.len());
    let mut routed_count = 0usize;
    let mut cache_hits = 0usize;
    let mut bytes_in = 0usize;
    let mut bytes_out = 0usize;

    for msg in messages {
        if msg.get("role").and_then(|r| r.as_str()) == Some("tool") {
            if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                let tc_id = msg.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
                let is_code = id_to_path
                    .get(tc_id)
                    .map(|p| is_code_file_path(p))
                    .unwrap_or(false);
                let eff_threshold = if has_write_tool && is_code {
                    cfg.code_threshold_chars
                } else {
                    cfg.threshold_chars
                };
                if content.chars().count() > eff_threshold {
                    let (doc, hit) = cache.get_or_index(content, cfg);
                    if hit {
                        cache_hits += 1;
                    }
                    let routed_text = route_single_doc(&doc, &query_tf, cfg.top_k);
                    bytes_in += content.len();
                    bytes_out += routed_text.len();
                    routed_count += 1;
                    let mut m = msg.clone();
                    m["content"] = Value::String(routed_text);
                    out.push(m);
                    continue;
                }
            }
        }
        out.push(msg.clone());
    }

    RolmRouteResult {
        messages: out,
        routed_count,
        cache_hits,
        bytes_in,
        bytes_out,
        semantic_routes: 0,
        semantic_cache_hits: 0,
        semantic_escalations: 0,
    }
}

/// Hybrid ROLM v2: Zen 5 lexical TF-IDF fast-path (`0.2 ms`) with automatic
/// AMD XDNA2 System 1 (`d3:edge` -> `d3:nano`, `output_tokens: 0`) semantic
/// expert reranking when lexical confidence falls below `lexical_fast_path_threshold`.
pub async fn route_messages_hybrid(
    cache: &RolmCache,
    sem_cache: &RolmSemanticCache,
    cfg: &RolmConfig,
    ranker: &impl SemanticRanker,
    messages: &[Value],
    user_prompt: &str,
    has_write_tool: bool,
) -> RolmRouteResult {
    if !cfg.enabled {
        return RolmRouteResult {
            messages: messages.to_vec(),
            routed_count: 0,
            cache_hits: 0,
            bytes_in: 0,
            bytes_out: 0,
            semantic_routes: 0,
            semantic_cache_hits: 0,
            semantic_escalations: 0,
        };
    }

    let id_to_path = collect_tool_call_paths(messages);
    let query_text = build_loop_query(user_prompt, messages);
    let query_tf = tokenize_weighted(&query_text);

    let mut out = Vec::with_capacity(messages.len());
    let mut routed_count = 0usize;
    let mut cache_hits = 0usize;
    let mut bytes_in = 0usize;
    let mut bytes_out = 0usize;
    let mut semantic_routes = 0usize;
    let mut semantic_cache_hits = 0usize;
    let mut semantic_escalations = 0usize;

    for msg in messages {
        if msg.get("role").and_then(|r| r.as_str()) == Some("tool") {
            if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                let tc_id = msg.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
                let is_code = id_to_path
                    .get(tc_id)
                    .map(|p| is_code_file_path(p))
                    .unwrap_or(false);
                let eff_threshold = if has_write_tool && is_code {
                    cfg.code_threshold_chars
                } else {
                    cfg.threshold_chars
                };
                if content.chars().count() > eff_threshold {
                    let (doc, hit) = cache.get_or_index(content, cfg);
                    if hit {
                        cache_hits += 1;
                    }
                    let (lex_scored, max_lex) = score_middle_chunks(&doc, &query_tf);
                    let need_semantic = cfg.semantic_enabled
                        && ranker.enabled()
                        && doc.chunks.len() > 2 + cfg.top_k
                        && max_lex < cfg.lexical_fast_path_threshold;

                    let routed_text = if !need_semantic {
                        let mut sel: HashSet<usize> = HashSet::new();
                        let mut picked = 0usize;
                        for &(idx, sc) in &lex_scored {
                            if picked >= cfg.top_k {
                                break;
                            }
                            if sc > 0.0 || picked == 0 {
                                sel.insert(idx);
                                picked += 1;
                            }
                        }
                        assemble_selected_chunks(&doc, sel)
                    } else {
                        let cand_budget = ranker.max_candidates(cfg.semantic_candidates);
                        let cands = top_salient_middle_candidates(&doc, &lex_scored, cand_budget);
                        let sem_key = RolmSemanticCache::make_key(&ranker.cache_namespace(), user_prompt, &doc.hash, &cands);
                        let chosen_chunks: Vec<usize> = if let Some(cached_idx) = sem_cache.get(&sem_key) {
                            semantic_cache_hits += 1;
                            cached_idx
                        } else {
                            let snippets: Vec<String> = cands
                                .iter()
                                .map(|&ci| doc.chunks[ci].salient_snippet.clone())
                                .collect();
                            match ranker.rank(user_prompt, &snippets).await {
                                Ok((positions, escalated)) => {
                                    semantic_routes += 1;
                                    if escalated {
                                        semantic_escalations += 1;
                                    }
                                    let picked: Vec<usize> = positions
                                        .into_iter()
                                        .filter_map(|pos| cands.get(pos).copied())
                                        .collect();
                                    sem_cache.insert(sem_key, picked.clone());
                                    picked
                                }
                                Err(_) => Vec::new(),
                            }
                        };

                        let mut sel: HashSet<usize> = HashSet::new();
                        for ci in chosen_chunks {
                            if sel.len() >= cfg.top_k {
                                break;
                            }
                            sel.insert(ci);
                        }
                        for &(idx, sc) in &lex_scored {
                            if sel.len() >= cfg.top_k {
                                break;
                            }
                            if sc > 0.15 {
                                sel.insert(idx);
                            }
                        }
                        if sel.is_empty() {
                            if let Some(&first) = cands.first() {
                                sel.insert(first);
                            } else if let Some(&(first, _)) = lex_scored.first() {
                                sel.insert(first);
                            }
                        }
                        assemble_selected_chunks(&doc, sel)
                    };

                    bytes_in += content.len();
                    bytes_out += routed_text.len();
                    routed_count += 1;
                    let mut m = msg.clone();
                    m["content"] = Value::String(routed_text);
                    out.push(m);
                    continue;
                }
            }
        }
        out.push(msg.clone());
    }

    RolmRouteResult {
        messages: out,
        routed_count,
        cache_hits,
        bytes_in,
        bytes_out,
        semantic_routes,
        semantic_cache_hits,
        semantic_escalations,
    }
}
