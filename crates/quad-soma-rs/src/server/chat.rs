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

pub(super) async fn execute(
    state: &ProxyState,
    raw_body: &[u8],
) -> Result<(Reply, tokio::time::Instant), String> {
    let start = tokio::time::Instant::now();
    let timeout = std::time::Duration::from_secs_f64(state.upstream_timeout_s);
    state.telemetry.inc_turns();
    let mut body: Value = match serde_json::from_slice(raw_body) {
        Ok(body) => body,
        Err(e) => {
            return Ok((
                Reply::BadRequest(format!("invalid json body: {e}")),
                start + timeout,
            ))
        }
    };
    let budget = match crate::budget::Budget::new(
        start,
        timeout,
        state.max_turn_generations,
        state.max_turn_transports,
        &mut body,
    ) {
        Ok(budget) => budget,
        Err(e) => return Ok((Reply::BadRequest(e), start + timeout)),
    };
    let deadline = budget.deadline;
    let work = crate::budget::CURRENT.scope(budget, async {
        let mut result = run(state, body).await;
        let buffered = match &mut result {
            Ok(Reply::Buffered {
                response,
                stream: false,
            }) => Some(response),
            _ => None,
        };
        // Some secondary checks are best effort. A denied admission stays terminal.
        crate::budget::CURRENT.with(|b| b.finish(buffered))?;
        result
    });
    let reply = tokio::time::timeout_at(deadline, work)
        .await
        .map_err(|_| crate::budget::DEADLINE.to_string())??;
    Ok((reply, deadline))
}

async fn run(state: &ProxyState, body: Value) -> Result<Reply, String> {
    let turn = match request::prepare(state, body).await {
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
