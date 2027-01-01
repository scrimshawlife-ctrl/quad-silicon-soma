use crate::http::ParsedUrl;
use serde_json::json;

pub async fn run_bench(
    base_url: &str,
    total_reqs: usize,
    conc: usize,
    warmup: usize,
    mode: &str,
) -> Result<(), String> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpStream;

    let base = ParsedUrl::parse(base_url)?;
    let (method, path, body): (&str, &str, Vec<u8>) = match mode {
        "health" => ("GET", "/health", Vec::new()),
        "chat-tool" => (
            "POST",
            "/v1/chat/completions",
            serde_json::to_vec(&json!({
                "model": "mock",
                "messages": [
                    {"role": "user", "content": "sum"},
                    {"role": "tool", "name": "read", "content": "ok data"}
                ],
                "tools": [{"function": {"name": "read"}}]
            }))
            .unwrap(),
        ),
        _ => (
            "POST",
            "/v1/chat/completions",
            serde_json::to_vec(&json!({
                "model": "mock",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap(),
        ),
    };
    let req_bytes = if body.is_empty() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: keep-alive\r\n\r\n",
            base.host, base.port
        )
        .into_bytes()
    } else {
        let mut h = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            base.host, base.port, body.len()
        )
        .into_bytes();
        h.extend_from_slice(&body);
        h
    };

    let conc = conc.max(1);

    async fn bench_one(
        r: &mut BufReader<tokio::net::tcp::OwnedReadHalf>,
        w: &mut tokio::net::tcp::OwnedWriteHalf,
        bytes: &[u8],
    ) -> Result<bool, String> {
        w.write_all(bytes).await.map_err(|e| e.to_string())?;
        w.flush().await.map_err(|e| e.to_string())?;
        let mut status_line = String::new();
        r.read_line(&mut status_line)
            .await
            .map_err(|e| e.to_string())?;
        let ok = status_line.contains(" 200 ");
        let mut cl = 0usize;
        loop {
            let mut h = String::new();
            r.read_line(&mut h).await.map_err(|e| e.to_string())?;
            let t = h.trim();
            if t.is_empty() {
                break;
            }
            if let Some(v) = t.to_ascii_lowercase().strip_prefix("content-length:") {
                cl = v.trim().parse().unwrap_or(0);
            }
        }
        if cl > 0 {
            let mut buf = vec![0u8; cl];
            r.read_exact(&mut buf).await.map_err(|e| e.to_string())?;
        }
        Ok(ok)
    }

    // Warmup on single keep-alive socket.
    {
        let sock = TcpStream::connect((base.host.as_str(), base.port))
            .await
            .map_err(|e| e.to_string())?;
        let _ = sock.set_nodelay(true);
        let (rh, mut wh) = sock.into_split();
        let mut r = BufReader::new(rh);
        for _ in 0..warmup {
            let _ = bench_one(&mut r, &mut wh, &req_bytes).await?;
        }
    }

    let t_start = std::time::Instant::now();
    let per_worker = (total_reqs + conc - 1) / conc;
    let mut handles = Vec::with_capacity(conc);
    for wi in 0..conc {
        let start = wi * per_worker;
        if start >= total_reqs {
            break;
        }
        let n = (total_reqs - start).min(per_worker);
        let host = base.host.clone();
        let port = base.port;
        let rb = req_bytes.clone();
        handles.push(tokio::spawn(async move {
            let sock = TcpStream::connect((host.as_str(), port))
                .await
                .map_err(|e| e.to_string())?;
            let _ = sock.set_nodelay(true);
            let (rh, mut wh) = sock.into_split();
            let mut r = BufReader::new(rh);
            let mut lat = Vec::with_capacity(n);
            let mut errs = 0usize;
            for _ in 0..n {
                let t0 = std::time::Instant::now();
                match bench_one(&mut r, &mut wh, &rb).await {
                    Ok(true) => lat.push(t0.elapsed().as_secs_f64() * 1000.0),
                    _ => errs += 1,
                }
            }
            Ok::<(Vec<f64>, usize), String>((lat, errs))
        }));
    }

    let mut all_lat = Vec::with_capacity(total_reqs);
    let mut total_errs = 0usize;
    for h in handles {
        let (l, e) = h.await.map_err(|e| e.to_string())??;
        all_lat.extend(l);
        total_errs += e;
    }
    let elapsed_s = t_start.elapsed().as_secs_f64().max(1e-6);
    all_lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| -> f64 {
        if all_lat.is_empty() {
            return 0.0;
        }
        let idx = (((all_lat.len() - 1) as f64) * p).round() as usize;
        (all_lat[idx] * 1000.0).round() / 1000.0
    };
    let out = json!({
        "url": base_url,
        "mode": mode,
        "requests": total_reqs,
        "concurrency": conc,
        "errors": total_errs,
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
        "req_per_s": ((all_lat.len() as f64 / elapsed_s) * 10.0).round() / 10.0,
        "elapsed_ms": (elapsed_s * 10000.0).round() / 10.0,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}
