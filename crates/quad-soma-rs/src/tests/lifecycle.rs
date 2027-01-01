//! Real loopback framing with deterministic model responses and no external services.
use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{timeout, Duration};

async fn fixture() -> (ProxyState, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mut state = mock_proxy();
    state.upstream_chat_url =
        ParsedUrl::parse(&format!("http://{addr}/v1/chat/completions")).unwrap();
    (state, listener)
}

async fn receive(listener: &TcpListener) -> (TcpStream, serde_json::Value) {
    let mut reader = BufReader::new(listener.accept().await.unwrap().0);
    let request = read_http_request(&mut reader).await.unwrap().unwrap();
    (
        reader.into_inner(),
        serde_json::from_slice(&request.body).unwrap(),
    )
}

async fn exchange(state: &ProxyState, payload: serde_json::Value, tail: &str) -> String {
    let mut sock = TcpStream::connect(start_proxy(state).await).await.unwrap();
    let body = payload.to_string();
    let connection = if tail.is_empty() {
        "close"
    } else {
        "keep-alive"
    };
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nConnection: {connection}\r\nContent-Length: {}\r\n\r\n{body}{tail}", body.len()
    );
    sock.write_all(wire.as_bytes()).await.unwrap();
    let mut out = String::new();
    timeout(Duration::from_secs(4), sock.read_to_string(&mut out))
        .await
        .unwrap()
        .unwrap();
    out
}

async fn reply(sock: &mut TcpStream, body: serde_json::Value) {
    write_http_response(
        sock,
        200,
        "OK",
        "application/json",
        body.to_string().as_bytes(),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn pipelined_chat_does_not_drop_next_request_or_reorder_system_messages() {
    let (mut state, up) = fixture().await;
    state.soul_md = "identity".into();
    state.tools_md = "only if tools".into();
    let gpu = tokio::spawn(async move {
        let (mut s, p) = receive(&up).await;
        assert_eq!(p["messages"][0]["content"], "caller\n\nidentity");
        reply(&mut s, json!({"choices":[{"message":{"content":"hello"}}]})).await;
    });
    let out = exchange(
        &state,
        json!({"messages":[{"role":"system","content":"caller"},
        {"role":"user","content":"Hi"}]}),
        "GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n",
    )
    .await;
    gpu.await.unwrap();
    assert_eq!(out.matches("HTTP/1.1 200").count(), 2);
    assert!(out.find("hello").unwrap() < out.find("quad-soma-rs").unwrap());
}

#[tokio::test]
async fn late_fragmented_call_uses_one_scan_and_emits_only_the_checked_response() {
    let (mut state, up) = fixture().await;
    let npu = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = npu.local_addr().unwrap();
    state.npu_cfg.enabled = true;
    state.npu_cfg.immune_enabled = true;
    state.npu_cfg.parallel_immune = true;
    state.npu_cfg.systemone_url =
        Some(ParsedUrl::parse(&format!("http://{addr}/v1/systemone")).unwrap());
    let scan = tokio::spawn(async move {
        let (mut s, _) = receive(&npu).await;
        reply(&mut s, json!({"answers":{"injection":{"noul":0.001}}})).await;
    });
    let gpu = tokio::spawn(async move {
        let (mut s, p) = receive(&up).await;
        assert_eq!(p["stream"], true);
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n").await.unwrap();
        for part in [
            "data: {\"choices\":[{\"delta\":{\"content\":\"preface\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_",
            "calls\":[{}]}}]}\n\n",
        ] {
            s.write_all(format!("{:x}\r\n{part}\r\n", part.len()).as_bytes())
                .await
                .unwrap();
        }
        drop(s);
        let (mut s, p) = receive(&up).await;
        assert_eq!(p["stream"], false);
        assert!(p.get("stream_options").is_none());
        reply(
            &mut s,
            json!({"choices":[{"finish_reason":"tool_calls","message":{
            "content":null, "tool_calls":[{"id":"checked","type":"function",
            "function":{"name":"lookup","arguments":"{}"}}]}}]}),
        )
        .await;
    });
    let out = exchange(
        &state,
        json!({"stream":true,"stream_options":{"include_usage":true},
        "tools":[{"type":"function","function":{"name":"lookup"}}],
        "messages":[{"role":"user","content":"check the result"},
        {"role":"tool","name":"lookup","content":"ordinary observation"}]}),
        "",
    )
    .await;
    scan.await.unwrap();
    gpu.await.unwrap();
    assert!(!out.contains("preface"));
    assert!(
        out.contains("checked") && out.contains("\"finish_reason\":\"tool_calls\""),
        "{out}"
    );
    assert_eq!(out.matches("data: [DONE]").count(), 1);
    let (totals, _) = state.telemetry.snapshot();
    assert_eq!((totals.immune_scans, totals.immune_cache_hits), (1, 0));
}

#[tokio::test]
async fn committed_stream_failure_never_appends_a_second_http_response() {
    let (state, up) = fixture().await;
    let gpu = tokio::spawn(async move {
        let (mut s, _) = receive(&up).await;
        s.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\npartial")
            .await
            .unwrap();
    });
    let out = exchange(
        &state,
        json!({"stream":true,"messages":[{"role":"user","content":"hello"}]}),
        "",
    )
    .await;
    gpu.await.unwrap();
    assert!(out.starts_with("HTTP/1.1 200"));
    assert_eq!(out.matches("HTTP/1.1").count(), 1);
}

#[tokio::test]
async fn schema_repair_cannot_loop_or_return_invalid_replacement() {
    let (state, up) = fixture().await;
    let gpu = tokio::spawn(async move {
        for idx in 0..2 {
            let (mut s, p) = receive(&up).await;
            if idx == 1 {
                assert!(p.to_string().contains("missing required"));
            }
            reply(
                &mut s,
                json!({"choices":[{"message":{"tool_calls":[
               {"function":{"name":"lookup","arguments":"{}"}}]}}]}),
            )
            .await;
        }
    });
    let out = exchange(
        &state,
        json!({"messages":[{"role":"user","content":"lookup"}],
        "tools":[{"function":{"name":"lookup","parameters":{"required":["key"]}}}]}),
        "",
    )
    .await;
    gpu.await.unwrap();
    assert!(
        out.starts_with("HTTP/1.1 502") && out.contains("after one repair"),
        "{out}"
    );
}

#[tokio::test]
async fn malformed_chat_is_a_client_error() {
    let out = exchange(&mock_proxy(), json!({"messages":"not an array"}), "").await;
    assert!(out.starts_with("HTTP/1.1 400"));
}

#[tokio::test]
async fn rejected_prewrite_does_not_return_the_original_candidate() {
    let (state, up) = fixture().await;
    let gpu = tokio::spawn(async move {
        let (mut s, _) = receive(&up).await;
        reply(&mut s, json!({"choices":[{"message":{"tool_calls":[{"id":"rejected",
          "function":{"name":"write_file","arguments":"{\"path\":\"/data.json\",\"content\":\"bad\"}"}}]}}]})).await;
        let (mut s, p) = receive(&up).await;
        assert!(p.get("tools").is_none() && p.get("tool_choice").is_none());
        reply(
            &mut s,
            json!({"choices":[{"message":{"content":"VERIFIED_CONTENT: also-bad"}}]}),
        )
        .await;
    });
    let out = exchange(
        &state,
        json!({
            "tools":[{"function":{"name":"write_file"}}],
            "messages":[{"role":"user","content":"Write /data.json"},
                        {"role":"tool","content":"new values"}]
        }),
        "",
    )
    .await;
    gpu.await.unwrap();
    assert!(
        out.starts_with("HTTP/1.1 502") && !out.contains("rejected"),
        "{out}"
    );
    let totals = state.telemetry.snapshot().0;
    assert_eq!((totals.write_audits, totals.write_corrections), (1, 0));
}

#[tokio::test]
async fn passthrough_delivers_data_before_upstream_end() {
    use tokio::io::AsyncBufReadExt;
    let (state, up) = fixture().await;
    let (release, wait) = tokio::sync::oneshot::channel();
    let gpu = tokio::spawn(async move {
        let (mut s, _) = receive(&up).await;
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: first\n\n").await.unwrap();
        wait.await.unwrap();
        s.write_all(b"data: [DONE]\n\n").await.unwrap();
    });
    let mut sock = TcpStream::connect(start_proxy(&state).await).await.unwrap();
    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true}"#;
    sock.write_all(
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    )
    .await
    .unwrap();
    let mut lines = BufReader::new(sock).lines();
    timeout(Duration::from_secs(3), async {
        while let Some(line) = lines.next_line().await.unwrap() {
            if line == "data: first" {
                return;
            }
        }
        panic!("stream closed before first event");
    })
    .await
    .unwrap();
    release.send(()).unwrap();
    gpu.await.unwrap();
    assert_eq!(lines.next_line().await.unwrap().as_deref(), Some(""));
    assert_eq!(
        lines.next_line().await.unwrap().as_deref(),
        Some("data: [DONE]")
    );
}
