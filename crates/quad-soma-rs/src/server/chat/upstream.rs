//! Backend transport and llama.cpp compatibility.
use super::super::ProxyState;
use crate::http::{http_request, open_upstream_sse_post};
use serde_json::Value;
use std::time::Duration;
use tokio::io::BufReader;
use tokio::net::TcpStream;

pub(in crate::server) struct Stream {
    pub status: u16,
    pub chunked: bool,
    pub reader: BufReader<TcpStream>,
    pub timeout: Duration,
}

impl Stream {
    pub async fn next(&mut self, max_chunk: usize) -> Result<Option<Vec<u8>>, String> {
        tokio::time::timeout(
            self.timeout,
            crate::http::read_next_sse_chunk(
                &mut self.reader,
                self.chunked,
                self.timeout,
                max_chunk,
            ),
        )
        .await
        .map_err(|_| "SSE read timeout".to_string())?
    }
}

fn headers(auth: &str) -> Vec<(&str, &str)> {
    let mut headers = vec![("Content-Type", "application/json")];
    if !auth.is_empty() {
        headers.push(("Authorization", auth));
    }
    headers
}

fn auth(state: &ProxyState) -> String {
    if state.api_key.is_empty() {
        String::new()
    } else {
        format!("Bearer {}", state.api_key)
    }
}

fn strip_reasoning(body_val: &mut Value) {
    if let Some(obj) = body_val.as_object_mut() {
        // llama-server with --reasoning off returns HTTP 400/500 if these keys are sent.
        obj.remove("reasoning");
        obj.remove("reasoning_effort");
    }
}

pub(super) async fn open(
    state: &ProxyState,
    mut payload: Value,
    direct: bool,
) -> Result<Stream, String> {
    if !direct {
        strip_reasoning(&mut payload);
    }
    let bytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
    let auth = auth(state);
    let timeout = Duration::from_secs_f64(state.upstream_timeout_s.max(5.0));
    let (status, chunked, reader) = tokio::time::timeout(
        timeout,
        open_upstream_sse_post(
            &state.upstream_chat_url,
            &headers(&auth),
            &bytes,
            state.upstream_timeout_s,
        ),
    )
    .await
    .map_err(|_| "upstream SSE headers timed out".to_string())??;
    Ok(Stream {
        status,
        chunked,
        reader,
        timeout,
    })
}

pub(super) async fn complete(state: &ProxyState, mut body_val: Value) -> Result<Value, String> {
    strip_reasoning(&mut body_val);
    let auth = auth(state);
    let headers = headers(&auth);
    let has_grammar = body_val.get("grammar").is_some();
    let mut body = serde_json::to_vec(&body_val).map_err(|e| e.to_string())?;
    let mut dropped_grammar = false;
    let mut last_err = String::new();
    for attempt in 0..3 {
        match http_request(
            "POST",
            &state.upstream_chat_url,
            &headers,
            &body,
            state.upstream_timeout_s,
        )
        .await
        {
            Ok((status, resp_bytes)) => {
                if attempt < 2
                    && has_grammar
                    && !dropped_grammar
                    && (status == 400 || status == 422)
                {
                    // Graceful fallback for non-llama.cpp OpenAI backends that reject `grammar`.
                    if let Some(obj) = body_val.as_object_mut() {
                        obj.remove("grammar");
                    }
                    body = serde_json::to_vec(&body_val).map_err(|e| e.to_string())?;
                    dropped_grammar = true;
                    continue;
                }
                if status == 502 && attempt < 2 {
                    last_err = format!(
                        "upstream HTTP 502: {}",
                        String::from_utf8_lossy(&resp_bytes)
                    );
                    tokio::time::sleep(Duration::from_millis(150 * (attempt + 1) as u64)).await;
                    continue;
                }
                if status >= 400 {
                    return Err(format!(
                        "upstream HTTP {status}: {}",
                        String::from_utf8_lossy(&resp_bytes)
                    ));
                }
                let response: Value = serde_json::from_slice(&resp_bytes)
                    .map_err(|e| format!("bad upstream json: {e}"))?;
                if !response["choices"][0]["message"].is_object() {
                    return Err("upstream completion has no assistant message".into());
                }
                return Ok(response);
            }
            Err(e) => {
                let low = e.to_ascii_lowercase();
                let transient = low.contains("read status")
                    || low.contains("connect")
                    || low.contains("reset")
                    || low.contains("broken pipe")
                    || low.contains("eof");
                last_err = e;
                if transient && attempt < 2 {
                    tokio::time::sleep(Duration::from_millis(150 * (attempt + 1) as u64)).await;
                    continue;
                }
                break;
            }
        }
    }
    Err(last_err)
}
