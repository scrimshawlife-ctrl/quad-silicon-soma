//! Route once, run the selected model work, then commit exactly one response.
mod dispatch;
mod events;
mod recovery;
mod request;
mod response;
mod upstream;

use super::ProxyState;
use crate::npu::ImmuneVerdict;
use request::{Route, Turn};
pub(super) use response::Reply;
use serde_json::Value;
use std::time::Instant;

pub(super) async fn execute(state: &ProxyState, raw_body: &[u8]) -> Result<Reply, String> {
    state.telemetry.inc_turns();
    let turn = match request::prepare(state, raw_body).await {
        Ok(turn) => turn,
        Err(message) => return Ok(Reply::BadRequest(message)),
    };
    let (response, verdict, stream) = match turn.route {
        Route::DirectStream => {
            let start = Instant::now();
            let source = upstream::open(state, turn.payload(&turn.spotted, true), true).await?;
            return Ok(Reply::live(source, start, None));
        }
        Route::SpeculativeStream => match dispatch::speculate(state, &turn).await? {
            dispatch::StreamDecision::Send(reply) => return Ok(reply),
            dispatch::StreamDecision::Buffer(verdict) => {
                // The original scan already finished. A fallback must not scan again.
                let response =
                    upstream::complete(state, turn.payload(&turn.spotted, false)).await?;
                (response, Some(verdict), true)
            }
        },
        Route::Buffered { scan, stream } => {
            let (response, verdict) = dispatch::buffered(state, &turn, scan).await?;
            (response, verdict, stream)
        }
    };
    let response = recovery::finish(state, &turn, response, verdict.as_ref()).await?;
    Ok(Reply::Buffered { response, stream })
}

fn extract_tool_calls(resp: &Value) -> Vec<Value> {
    resp["choices"][0]["message"]["tool_calls"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

fn extract_content(resp: &Value) -> String {
    resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn blocked_targets(verdict: &ImmuneVerdict, turn: &Turn) -> Vec<String> {
    if !verdict.is_injection {
        return Vec::new();
    }
    verdict
        .hijack_tools
        .iter()
        .filter(|name| !crate::npu::is_tool_authorized_by_user(name, &turn.user_prompt))
        .cloned()
        .collect()
}
