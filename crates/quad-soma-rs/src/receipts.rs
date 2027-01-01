//! Cross-language canonical SHA-256 receipt sealing & verification.
//!
//! Zero external dependencies: pure-Rust FIPS 180-4 SHA-256 + canonical JSON
//! serializer matching Python's:
//!   `json.dumps(payload_without_seal, sort_keys=True, separators=(",", ":"), ensure_ascii=True)`
//!
//! Inspired by `phase-attn` cross-language receipts so every benchmark JSON
//! committed under `reports/` is cryptographically verifiable by both Rust
//! (`quad-soma-rs verify-receipt`) and Python (`python -m quad_soma.receipts verify`).

use serde_json::{json, Value};

pub const RECEIPT_SCHEMA: &str = "quad-soma-receipt-v1";
pub const RECEIPT_ALGORITHM: &str = "sha256-canonical-json";

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn push_canonical_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    use std::fmt::Write;
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn format_canonical_float(v: f64) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if v == 0.0 {
        return "0.0".to_string();
    }
    let s = format!("{v:.12e}");
    let (mant_raw, exp_raw) = s.split_once('e').unwrap_or((&s, "0"));
    let mant = mant_raw.trim_end_matches('0').trim_end_matches('.');
    let exp: i32 = exp_raw.parse().unwrap_or(0);
    format!("{mant}e{exp}")
}

fn push_canonical_json(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&format_canonical_float(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => push_canonical_string(out, s),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_canonical_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_canonical_string(out, k);
                out.push(':');
                push_canonical_json(out, v);
            }
            out.push('}');
        }
    }
}

/// Emit canonical JSON matching Python's `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True)`.
pub fn canonical_json_string(value: &Value) -> String {
    let mut out = String::new();
    push_canonical_json(&mut out, value);
    out
}

pub fn strip_seal(val: &Value) -> Result<Value, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "receipt root must be a JSON object".to_string())?;
    let mut clean = obj.clone();
    clean.shift_remove("receipt_seal");
    Ok(Value::Object(clean))
}

pub fn compute_receipt_digest(val: &Value) -> Result<(String, usize), String> {
    let body = strip_seal(val)?;
    let canon = canonical_json_string(&body);
    let bytes = canon.as_bytes();
    Ok((sha256_hex(bytes), bytes.len()))
}

pub fn seal_receipt_value(val: &Value) -> Result<Value, String> {
    let mut obj = strip_seal(val)?
        .as_object()
        .cloned()
        .ok_or_else(|| "receipt root must be a JSON object".to_string())?;
    let canon = canonical_json_string(&Value::Object(obj.clone()));
    let bytes = canon.as_bytes();
    let digest = sha256_hex(bytes);
    obj.insert(
        "receipt_seal".to_string(),
        json!({
            "schema": RECEIPT_SCHEMA,
            "algorithm": RECEIPT_ALGORITHM,
            "sha256": digest,
            "canonical_bytes": bytes.len(),
        }),
    );
    Ok(Value::Object(obj))
}

pub fn verify_receipt_value(val: &Value) -> Result<(String, usize), String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "receipt root must be a JSON object".to_string())?;
    let seal = obj
        .get("receipt_seal")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "missing receipt_seal object".to_string())?;
    let schema = seal.get("schema").and_then(|v| v.as_str()).unwrap_or("");
    if schema != RECEIPT_SCHEMA {
        return Err(format!("invalid schema '{schema}' (expected '{RECEIPT_SCHEMA}')"));
    }
    let algo = seal.get("algorithm").and_then(|v| v.as_str()).unwrap_or("");
    if algo != RECEIPT_ALGORITHM {
        return Err(format!(
            "invalid algorithm '{algo}' (expected '{RECEIPT_ALGORITHM}')"
        ));
    }
    let recorded_sha = seal.get("sha256").and_then(|v| v.as_str()).unwrap_or("");
    let recorded_len = seal
        .get("canonical_bytes")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "missing or invalid canonical_bytes".to_string())? as usize;

    let (actual_sha, actual_len) = compute_receipt_digest(val)?;
    if recorded_len != actual_len {
        return Err(format!(
            "canonical_bytes mismatch: recorded {recorded_len}, actual {actual_len}"
        ));
    }
    if recorded_sha != actual_sha {
        return Err(format!(
            "sha256 mismatch: recorded {recorded_sha}, actual {actual_sha}"
        ));
    }
    Ok((actual_sha, actual_len))
}
