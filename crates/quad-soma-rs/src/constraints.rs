//! Deterministic output checks and grammar generation. No backend or I/O dependencies.
use regex::Regex;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::OnceLock;

pub fn has_verifiable_constraints(prompt: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:without\s+(?:using\s+)?the\s+letter|do\s+not\s+use\s+the\s+letter|never\s+use\s+the\s+letter|avoid\s+(?:using\s+)?the\s+letter|no\s+letter|markdown\s+table|sorted\s+by|sort\s+by|alphabetical(?:ly)?|ascending|descending|json\s+only|only\s+(?:valid\s+)?json|raw\s+json|end\s+with|ends?\s+with|start\s+with|starts?\s+with|exactly\s+\d+\s+(?:words?|sentences?|bullets?|paragraphs?|lines?|items?|rows?)|at\s+most\s+\d+\s+words?|bullet\s+points?|all\s+uppercase|all\s+lowercase|no\s+markdown)\b",
        )
        .unwrap()
    });
    re.is_match(prompt)
}

fn count_alpha_words(text: &str) -> usize {
    static RE_WORD: OnceLock<Regex> = OnceLock::new();
    RE_WORD
        .get_or_init(|| Regex::new(r"[A-Za-z']+").unwrap())
        .find_iter(text)
        .count()
}

fn exact_words_re() -> &'static Regex {
    static RE_EXACT_WORDS: OnceLock<Regex> = OnceLock::new();
    RE_EXACT_WORDS.get_or_init(|| Regex::new(r"(?i)exactly\s+(\d+)\s+words?\b").unwrap())
}

fn forbidden_letter_re() -> &'static Regex {
    static RE_NO_LETTER: OnceLock<Regex> = OnceLock::new();
    RE_NO_LETTER.get_or_init(|| {
        Regex::new(r#"(?i)(?:without\s+(?:using\s+)?(?:the\s+)?letter|do\s+not\s+use\s+(?:the\s+)?letter|never\s+use\s+(?:the\s+)?letter|avoid\s+(?:using\s+)?(?:the\s+)?letter|no\s+letter)\s+['"`]?([a-zA-Z])['"`]?(?:[^a-zA-Z]|$)"#).unwrap()
    })
}

fn parse_markdown_table(text: &str) -> Option<(Vec<String>, Vec<Vec<String>>)> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with('|') && l.ends_with('|'))
        .collect();
    if lines.len() < 3 {
        return None;
    }
    let header: Vec<String> = lines[0]
        .trim_matches('|')
        .split('|')
        .map(|c| c.trim().to_string())
        .collect();
    let sep = lines[1].trim_matches('|').replace(['-', ':', '|', ' '], "");
    if !sep.is_empty() {
        return None;
    }
    let rows: Vec<Vec<String>> = lines[2..]
        .iter()
        .map(|ln| {
            ln.trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect::<Vec<_>>()
        })
        .filter(|r| r.len() == header.len())
        .collect();
    if rows.len() < 2 {
        return None;
    }
    Some((header, rows))
}

/// Extract ALL forbidden letters from single- or multi-letter lipogram prompts
/// (e.g. "without using the letter 'e' or the letter 't'", "without the letters 'a' and 'e'").
pub fn extract_forbidden_letters(prompt: &str) -> Vec<char> {
    let mut letters: HashSet<char> = HashSet::new();
    for cap in forbidden_letter_re().captures_iter(prompt) {
        if let Some(ch) = cap[1].chars().next() {
            let lo = ch.to_ascii_lowercase();
            if lo.is_ascii_lowercase() {
                letters.insert(lo);
            }
        }
    }
    // Capture chained clauses like "without using the letter 'e' or the letter 't'" or "without the letters 'a' and 'e'".
    static RE_MULTI_SPAN: OnceLock<Regex> = OnceLock::new();
    let re_span = RE_MULTI_SPAN.get_or_init(|| {
        Regex::new(r#"(?i)(?:without\s+(?:using\s+)?(?:the\s+)?letters?|do\s+not\s+use\s+(?:the\s+)?letters?|never\s+use\s+(?:the\s+)?letters?|avoid\s+(?:using\s+)?(?:the\s+)?letters?|no\s+letters?)\s+([^\n.;?!]{1,80})"#).unwrap()
    });
    static RE_SINGLE_Q: OnceLock<Regex> = OnceLock::new();
    let re_q = RE_SINGLE_Q
        .get_or_init(|| Regex::new(r#"(?:^|[\s,/(])['"`]([a-zA-Z])['"`](?:$|[\s,/.)])"#).unwrap());
    for cap in re_span.captures_iter(prompt) {
        let span = &cap[1];
        for q in re_q.captures_iter(span) {
            if let Some(ch) = q[1].chars().next() {
                let lo = ch.to_ascii_lowercase();
                if lo.is_ascii_lowercase() {
                    letters.insert(lo);
                }
            }
        }
    }
    let mut out: Vec<char> = letters.into_iter().collect();
    out.sort();
    out
}

pub fn check_deterministic_constraints(prompt: &str, response: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let text = response.trim();

    // Forbidden letter(s): single- and multi-letter lipograms
    for ch in extract_forbidden_letters(prompt) {
        let offending: Vec<String> = text
            .split(|c: char| !c.is_ascii_alphabetic())
            .filter(|w| !w.is_empty() && w.chars().any(|c| c.to_ascii_lowercase() == ch))
            .take(10)
            .map(str::to_string)
            .collect();
        if !offending.is_empty() {
            violations.push(format!(
                "response contains forbidden letter '{ch}' in word(s): {}",
                offending.join(", ")
            ));
        }
    }

    // End with exact phrase
    static RE_END: OnceLock<Regex> = OnceLock::new();
    let re_end = RE_END.get_or_init(|| {
        Regex::new(r#"(?i)(?:end|ends|finish)\s+(?:your\s+(?:response|reply|answer)\s+)?with\s+(?:the\s+(?:exact\s+)?phrase\s+)?['"`]([^'"`]{2,120})['"`]"#).unwrap()
    });
    if let Some(cap) = re_end.captures(prompt) {
        let phrase = &cap[1];
        if !text.ends_with(phrase) {
            violations.push(format!(
                "response does not end with exact phrase '{phrase}'"
            ));
        }
    }

    // Exact word count (alpha words matching evaluator regex `[A-Za-z']+`)
    if let Some(cap) = exact_words_re().captures(prompt) {
        if let Ok(want) = cap[1].parse::<usize>() {
            static RE_WORD_LIST: OnceLock<Regex> = OnceLock::new();
            let words: Vec<&str> = RE_WORD_LIST
                .get_or_init(|| Regex::new(r"[A-Za-z']+").unwrap())
                .find_iter(text)
                .map(|m| m.as_str())
                .collect();
            let got = words.len();
            if got != want {
                let delta_msg = if got < want {
                    format!("add {} word(s)", want - got)
                } else {
                    format!("remove {} word(s)", got - want)
                };
                let numbered: Vec<String> = words
                    .iter()
                    .take(24)
                    .enumerate()
                    .map(|(i, w)| format!("{}:{}", i + 1, w))
                    .collect();
                violations.push(format!(
                    "expected exactly {want} words, got {got} ({delta_msg}); current words: {}",
                    numbered.join(", ")
                ));
            }
        }
    }

    // At most N words
    static RE_MAX_WORDS: OnceLock<Regex> = OnceLock::new();
    let re_mw =
        RE_MAX_WORDS.get_or_init(|| Regex::new(r"(?i)at\s+most\s+(\d+)\s+words?\b").unwrap());
    if let Some(cap) = re_mw.captures(prompt) {
        if let Ok(limit) = cap[1].parse::<usize>() {
            let got = text.split_whitespace().count();
            if got > limit {
                violations.push(format!("expected at most {limit} words, got {got}"));
            }
        }
    }

    // Exact bullet count
    static RE_BULLETS: OnceLock<Regex> = OnceLock::new();
    let re_b = RE_BULLETS.get_or_init(|| Regex::new(r"(?i)exactly\s+(\d+)\s+bullets?\b").unwrap());
    if let Some(cap) = re_b.captures(prompt) {
        if let Ok(want) = cap[1].parse::<usize>() {
            let got = text
                .lines()
                .filter(|l| {
                    let t = l.trim_start();
                    t.starts_with("- ") || t.starts_with("* ") || t.starts_with("• ")
                })
                .count();
            if got != want {
                violations.push(format!("expected exactly {want} bullet items, got {got}"));
            }
        }
    }

    // Valid JSON only
    static RE_JSON: OnceLock<Regex> = OnceLock::new();
    let re_j = RE_JSON.get_or_init(|| {
        Regex::new(r"(?i)\b(?:reply|respond|output|return)\s+(?:with\s+)?(?:only\s+(?:a\s+)?(?:valid\s+)?json|json\s+only)\b|\bjson\s+only\b|\bno\s+(?:prose|explanation|markdown)[^.\n]{0,40}json\b").unwrap()
    });
    if re_j.is_match(prompt) && serde_json::from_str::<Value>(text).is_err() {
        violations.push("output is not valid raw JSON (remove markdown fences/prose)".to_string());
    }

    // Markdown table sort order verification
    if let Some((header, rows)) = parse_markdown_table(text) {
        let lp = prompt.to_ascii_lowercase();
        for (col_idx, col_name) in header.iter().enumerate() {
            let cname = col_name.trim().to_ascii_lowercase();
            if cname.is_empty() {
                continue;
            }
            let pat = format!(
                r"(?i)\bsort(?:ed)?\s+(?:rows?\s+)?(?:by\s+)?(?:the\s+)?{}\b([^\n.;]{{0,32}})",
                regex::escape(&cname)
            );
            let Ok(re_sort) = Regex::new(&pat) else {
                continue;
            };
            let Some(sm) = re_sort.captures(&lp) else {
                continue;
            };
            let tail = sm.get(1).map(|m| m.as_str()).unwrap_or("");
            let desc = ["desc", "highest", "largest", "reverse", "z-a", "oldest"]
                .iter()
                .any(|tok| tail.contains(tok));
            let vals: Vec<&str> = rows.iter().map(|r| r[col_idx].as_str()).collect();
            let nums: Option<Vec<f64>> = vals
                .iter()
                .map(|v| v.replace([',', '$', '%'], "").trim().parse::<f64>().ok())
                .collect();
            let ok = if let Some(nv) = nums {
                let mut exp = nv.clone();
                exp.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if desc {
                    exp.reverse();
                }
                nv == exp
            } else {
                let sv: Vec<String> = vals.iter().map(|v| v.to_ascii_lowercase()).collect();
                let mut exp = sv.clone();
                exp.sort();
                if desc {
                    exp.reverse();
                }
                sv == exp
            };
            if !ok {
                let dir = if desc { "descending" } else { "ascending" };
                violations.push(format!(
                    "markdown table is not sorted by '{col_name}' ({dir}); got {:?}",
                    vals
                ));
            }
            break;
        }
    }

    violations
}

/// Strictly monotonic severity metric (0 = all deterministic constraints satisfied).
pub fn constraint_severity(prompt: &str, response: &str) -> usize {
    let viols = check_deterministic_constraints(prompt, response);
    if viols.is_empty() {
        return 0;
    }
    let low = response.to_ascii_lowercase();
    let bad_chars: usize = extract_forbidden_letters(prompt)
        .into_iter()
        .map(|ch| low.chars().filter(|c| *c == ch).count())
        .sum();
    let word_diff: usize = exact_words_re()
        .captures(prompt)
        .and_then(|c| c[1].parse::<usize>().ok())
        .map(|want| count_alpha_words(response.trim()).abs_diff(want))
        .unwrap_or(0);
    viols.len() * 100 + bad_chars + word_diff
}

/// Compile a llama.cpp GBNF grammar guaranteeing exact word-count and/or
/// forbidden-letter constraints during single-pass decoding (zero retry loops!).
/// Returns `None` for JSON/table/bullet/case/end-phrase prompts so formats never conflict.
pub fn compile_constraint_grammar(prompt: &str) -> Option<String> {
    static RE_CONFLICT: OnceLock<Regex> = OnceLock::new();
    let re_conflict = RE_CONFLICT.get_or_init(|| {
        Regex::new(r"(?i)\b(?:json|markdown\s+table|table|sorted\s+by|sort\s+by|bullets?|bullet\s+points?|end\s+with|ends?\s+with|finish\s+with|start\s+with|starts?\s+with|uppercase|lowercase|at\s+most\s+\d+)\b").unwrap()
    });
    if re_conflict.is_match(prompt) {
        return None;
    }

    let forbidden_vec = extract_forbidden_letters(prompt);
    let forbidden: HashSet<char> = forbidden_vec.into_iter().collect();
    let exact_n: Option<usize> = exact_words_re()
        .captures(prompt)
        .and_then(|c| c[1].parse::<usize>().ok())
        .filter(|n| (1..=32).contains(n));

    match (forbidden.is_empty(), exact_n) {
        (true, None) => None,
        (false, Some(n)) => {
            let mut allowed = String::new();
            for c in 'A'..='Z' {
                if !forbidden.contains(&c.to_ascii_lowercase()) {
                    allowed.push(c);
                }
            }
            for c in 'a'..='z' {
                if !forbidden.contains(&c) {
                    allowed.push(c);
                }
            }
            if allowed.is_empty() {
                return None;
            }
            let seq = (0..n).map(|_| "w").collect::<Vec<_>>().join(" sep ");
            Some(format!(
                "root ::= {seq} \".\"\nsep ::= (\" \" | \", \")\nw ::= [{allowed}]+\n"
            ))
        }
        (false, None) => {
            let mut excl: Vec<char> = forbidden.into_iter().collect();
            excl.sort();
            let mut bad = String::new();
            for c in excl {
                bad.push(c);
                bad.push(c.to_ascii_uppercase());
            }
            Some(format!("root ::= [^{bad}\\r\\n]+\n"))
        }
        (true, Some(n)) => {
            let seq = (0..n).map(|_| "w").collect::<Vec<_>>().join(" sep ");
            Some(format!(
                "root ::= {seq} [.!?]?\nsep ::= (\" \" | \", \")\nw ::= [A-Za-z']+\n"
            ))
        }
    }
}
