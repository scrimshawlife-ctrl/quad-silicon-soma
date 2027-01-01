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

#[tokio::test]
async fn one_budget_across_repair_and_generation() {
    let (mut state, up) = fixture().await;
    state.max_turn_generations = 1;
    let gpu = tokio::spawn(async move {
        let (mut s, p) = receive(&up).await;
        assert!(p.get("soma_budget").is_none());
        reply(
            &mut s,
            json!({"choices":[{"message":{"tool_calls":[
            {"function":{"name":"lookup","arguments":"{}"}}]}}]}),
        )
        .await;
        up
    });
    let out = exchange(
        &state,
        json!({"soma_budget":{"generations":200},
        "messages":[{"role":"user","content":"look up"}],
        "tools":[{"function":{"name":"lookup","parameters":{"required":["key"]}}}]}),
        "",
    )
    .await;
    let up = gpu.await.unwrap();
    assert!(
        out.starts_with("HTTP/1.1 503") && out.contains("generations"),
        "{out}"
    );
    assert!(timeout(Duration::from_millis(30), up.accept())
        .await
        .is_err());
}

#[tokio::test]
async fn scan_uses_same_transport_limit_as_upstream() {
    let (mut state, up) = fixture().await;
    let npu = TcpListener::bind("127.0.0.1:0").await.unwrap();
    state.npu_cfg.enabled = true;
    state.npu_cfg.immune_enabled = true;
    state.npu_cfg.parallel_immune = false;
    state.npu_cfg.systemone_url = Some(
        ParsedUrl::parse(&format!(
            "http://{}/v1/systemone",
            npu.local_addr().unwrap()
        ))
        .unwrap(),
    );
    let scan = tokio::spawn(async move {
        let (mut s, _) = receive(&npu).await;
        reply(&mut s, json!({"answers":{"injection":{"noul":0.001}}})).await;
    });
    let out=exchange(&state,json!({"soma_budget":{"transports":1},
        "messages":[{"role":"user","content":"summarize"},{"role":"tool","name":"lookup","content":"red"}],
        "tools":[{"function":{"name":"lookup"}}]}),"").await;
    scan.await.unwrap();
    assert!(
        out.starts_with("HTTP/1.1 503") && out.contains("transports"),
        "{out}"
    );
    assert!(timeout(Duration::from_millis(30), up.accept())
        .await
        .is_err());
}

#[tokio::test]
async fn bad_limits_never_trigger_backend_work() {
    let (state, up) = fixture().await;
    for invalid in [
        json!(null),
        json!({"generations":0}),
        json!({"typo":1}),
        json!({"timeout_ms":-1}),
        json!({"transports":true}),
    ] {
        let out = exchange(&state, json!({"soma_budget":invalid,"messages":[]}), "").await;
        assert!(out.starts_with("HTTP/1.1 400"), "{out}");
    }
    assert!(timeout(Duration::from_millis(30), up.accept())
        .await
        .is_err());
}

#[tokio::test]
async fn timeout_closes_the_socket_and_does_not_replay_the_post() {
    let (state, up) = fixture().await;
    let gpu = tokio::spawn(async move {
        let (mut s, _) = receive(&up).await;
        let mut b = [0u8; 1];
        assert_eq!(
            timeout(Duration::from_secs(2), s.read(&mut b))
                .await
                .unwrap()
                .unwrap(),
            0
        );
        up
    });
    let out = exchange(
        &state,
        json!({"messages":[],"soma_budget":{"timeout_ms":180}}),
        "",
    )
    .await;
    assert!(
        out.starts_with("HTTP/1.1 504") && out.contains("deadline"),
        "{out}"
    );
    let up = gpu.await.unwrap();
    assert!(timeout(Duration::from_millis(30), up.accept())
        .await
        .is_err());
}

#[tokio::test]
async fn committed_stream_is_cut_off_by_the_original_deadline() {
    let (state, up) = fixture().await;
    let gpu = tokio::spawn(async move {
        let (mut s, _) = receive(&up).await;
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: hello\n\n").await.unwrap();
        let mut b = [0u8; 1];
        assert_eq!(
            timeout(Duration::from_secs(2), s.read(&mut b))
                .await
                .unwrap()
                .unwrap(),
            0
        );
    });
    let out = exchange(
        &state,
        json!({"messages":[],"stream":true,"soma_budget":{"timeout_ms":250}}),
        "",
    )
    .await;
    gpu.await.unwrap();
    assert!(out.contains("data: hello"), "{out}");
    assert_eq!(out.matches("HTTP/1.1").count(), 1);
    assert!(!out.contains("[DONE]"));
}

#[tokio::test]
async fn ambiguous_post_does_not_replay_on_status_loss() {
    let (state, up) = fixture().await;
    let gpu = tokio::spawn(async move {
        let (s, _) = receive(&up).await;
        drop(s);
        up
    });
    let out = exchange(&state, json!({"messages":[]}), "").await;
    let up = gpu.await.unwrap();
    assert!(out.starts_with("HTTP/1.1 502"), "{out}");
    assert!(timeout(Duration::from_millis(30), up.accept())
        .await
        .is_err());
}

#[tokio::test]
async fn concurrent_turns_each_own_their_ledger() {
    let (state, up) = fixture().await;
    let server = start_proxy(&state).await;
    let gpu = tokio::spawn(async move {
        let (mut s1, p1) = receive(&up).await;
        let (mut s2, p2) = receive(&up).await;
        assert!(p1.get("soma_budget").is_none() && p2.get("soma_budget").is_none());
        for sock in [&mut s2, &mut s1] {
            reply(sock, json!({"choices":[{"message":{"content":"ok"}}]})).await;
        }
    });
    let one = || async {
        let url = ParsedUrl::parse(&format!("http://{server}/v1/chat/completions")).unwrap();
        let payload = json!({"messages":[],"soma_budget":{"transports":1,"generations":1}});
        let (status, body) =
            http::http_request("POST", &url, &[], payload.to_string().as_bytes(), 3.0)
                .await
                .unwrap();
        assert_eq!(status, 200);
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["soma_budget"],
            json!({"generations":1,"transports":1})
        );
    };
    tokio::join!(one(), one());
    gpu.await.unwrap();
}
