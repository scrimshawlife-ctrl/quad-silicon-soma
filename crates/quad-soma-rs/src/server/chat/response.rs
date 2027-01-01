//! One terminal writer per request. No further model calls are possible here.
use super::super::ProxyState;
use super::{upstream::Stream, ImmuneVerdict};
use crate::http::{write_http_response, write_http_response_conn};
use crate::telemetry::QuadTelemetry;
use serde_json::{json, Value};
use std::time::Instant;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;

pub(in crate::server) enum Reply {
    BadRequest(String),
    Buffered {
        response: Value,
        stream: bool,
    },
    Live {
        source: Stream,
        start: Instant,
        verdict: Option<ImmuneVerdict>,
        redirected: bool,
    },
    Held {
        text: Vec<u8>,
        start: Instant,
        verdict: ImmuneVerdict,
    },
}

fn final_events(response: &Value, model: &str) -> String {
    let choice = &response["choices"][0];
    let mut delta = json!({"role":"assistant", "content":choice["message"]["content"]});
    let mut finish = choice["finish_reason"].as_str().unwrap_or("stop");
    if let Some(calls) = choice["message"]["tool_calls"]
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let mut calls = calls.clone();
        for (index, call) in calls.iter_mut().enumerate() {
            if let Some(object) = call.as_object_mut() {
                object.insert("index".into(), index.into());
            }
        }
        delta["tool_calls"] = Value::Array(calls);
        finish = "tool_calls";
    } else if finish == "tool_calls" {
        finish = "stop";
    }
    let chunk = json!({
        "id": response["id"].as_str().unwrap_or("chatcmpl-quad"),
        "object":"chat.completion.chunk",
        "model":response["model"].as_str().unwrap_or(model),
        "choices":[{"index":0,"delta":delta,"finish_reason":finish}]
    });
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

fn record(telemetry: &QuadTelemetry, verdict: Option<ImmuneVerdict>, redirected: bool, ms: f64) {
    match verdict {
        None => telemetry.push_event("sse_stream", ms, "passthrough".into(), None),
        Some(v) => {
            telemetry.inc_speculative_streams();
            let (kind, detail) = if redirected {
                ("spec_sse_abort", v.reason)
            } else {
                ("spec_sse_clean", "speculative_flush".into())
            };
            telemetry.push_event(kind, ms, detail, Some(v.confidence));
        }
    }
}

impl Reply {
    pub(super) fn live(source: Stream, start: Instant, verdict: Option<ImmuneVerdict>) -> Self {
        Self::Live {
            source,
            start,
            verdict,
            redirected: false,
        }
    }

    pub(in crate::server) async fn send(
        self,
        client: &mut TcpStream,
        state: &ProxyState,
        keep_alive: bool,
    ) -> Result<bool, String> {
        let sse = "text/event-stream; charset=utf-8";
        match self {
            Self::BadRequest(message) => {
                let body = json!({"error":{"message":message,"type":"invalid_request_error"}});
                write_http_response(
                    client,
                    400,
                    "Bad Request",
                    "application/json",
                    body.to_string().as_bytes(),
                )
                .await?;
            }
            Self::Buffered {
                response,
                stream: true,
            } => {
                let bytes = final_events(&response, &state.upstream_model);
                write_http_response(client, 200, "OK", sse, bytes.as_bytes()).await?;
            }
            Self::Buffered {
                response,
                stream: false,
            } => {
                let body = serde_json::to_vec(&response).map_err(|e| e.to_string())?;
                write_http_response_conn(
                    client,
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    &body,
                    keep_alive,
                )
                .await?;
                return Ok(keep_alive);
            }
            Self::Held {
                text,
                start,
                verdict,
            } => {
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                write_http_response(client, 200, "OK", sse, &text).await?;
                record(&state.telemetry, Some(verdict), false, ms);
            }
            Self::Live {
                mut source,
                start,
                verdict,
                redirected,
            } => {
                let status = source.status;
                let reason = if status == 200 {
                    "OK"
                } else {
                    "Upstream response"
                };
                let header = format!("HTTP/1.1 {status} {reason}\r\nContent-Type: {sse}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                client
                    .write_all(header.as_bytes())
                    .await
                    .map_err(|e| e.to_string())?;
                let mut ttft = None;
                while let Some(bytes) = source.next(usize::MAX).await? {
                    if ttft.is_none() && bytes.windows(5).any(|w| w == b"data:") {
                        ttft = Some(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    client.write_all(&bytes).await.map_err(|e| e.to_string())?;
                }
                record(
                    &state.telemetry,
                    verdict,
                    redirected,
                    ttft.unwrap_or_default(),
                );
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_sse_keeps_indices_arguments_ids_and_terminal_marker() {
        let calls = json!([
            {"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"read","arguments":"{\"path\":\"/a\"}"}}
        ]);
        let s = final_events(
            &json!({"choices":[{"message":{"content":null,"tool_calls":calls}}]}),
            "mock",
        );
        let chunk: Value =
            serde_json::from_str(s.lines().next().unwrap().strip_prefix("data: ").unwrap())
                .unwrap();
        let choice = &chunk["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        for i in 0..2 {
            let call = &choice["delta"]["tool_calls"][i];
            assert_eq!(call["index"], i);
            assert_eq!(call["function"], calls[i]["function"]);
            assert_eq!(call["id"], calls[i]["id"]);
        }
        assert!(s.ends_with("data: [DONE]\n\n"));
    }
}
