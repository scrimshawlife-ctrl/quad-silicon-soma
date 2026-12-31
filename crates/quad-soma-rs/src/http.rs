use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

const MAX_IDLE_PER_HOST: usize = 8;

fn conn_pool() -> &'static Mutex<HashMap<(String, u16), Vec<TcpStream>>> {
    static POOL: OnceLock<Mutex<HashMap<(String, u16), Vec<TcpStream>>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(HashMap::new()))
}

fn take_pooled(host: &str, port: u16) -> Option<TcpStream> {
    conn_pool()
        .lock()
        .unwrap()
        .get_mut(&(host.to_string(), port))
        .and_then(|v| v.pop())
}

fn put_pooled(host: &str, port: u16, sock: TcpStream) {
    let mut g = conn_pool().lock().unwrap();
    let v = g.entry((host.to_string(), port)).or_default();
    if v.len() < MAX_IDLE_PER_HOST {
        v.push(sock);
    }
}

#[derive(Debug, Clone)]
pub struct ParsedUrl {
    pub host: String,
    pub port: u16,
    pub path: String,
}

impl ParsedUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let rest = s
            .strip_prefix("http://")
            .ok_or_else(|| format!("only http:// URLs supported: {raw}"))?;
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        let (host, port) = match host_port.rfind(':') {
            Some(i) => (
                host_port[..i].to_string(),
                host_port[i + 1..]
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port in {raw}"))?,
            ),
            None => (host_port.to_string(), 80),
        };
        Ok(Self {
            host,
            port,
            path: path.to_string(),
        })
    }

    pub fn join(&self, suffix: &str) -> Self {
        let base = self.path.trim_end_matches('/');
        let suf = if suffix.starts_with('/') {
            suffix.to_string()
        } else {
            format!("/{suffix}")
        };
        Self {
            host: self.host.clone(),
            port: self.port,
            path: format!("{base}{suf}"),
        }
    }
}

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub target: String,
    #[allow(dead_code)]
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or(&self.target)
    }
}

pub async fn read_http_request<S>(stream: &mut BufReader<S>) -> Result<Option<HttpRequest>, String>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut first = String::new();
    let n = stream
        .read_line(&mut first)
        .await
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let first = first.trim_end_matches(&['\r', '\n'][..]);
    if first.is_empty() {
        return Ok(None);
    }
    let mut parts = first.split_whitespace();
    let method = parts.next().ok_or("missing method")?.to_string();
    let target = parts.next().ok_or("missing target")?.to_string();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let m = stream
            .read_line(&mut line)
            .await
            .map_err(|e| format!("read header: {e}"))?;
        if m == 0 {
            break;
        }
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let body = if is_chunked {
        read_chunked_body(stream).await?
    } else if let Some(cl) = headers.get("content-length") {
        let len = cl
            .parse::<usize>()
            .map_err(|_| "invalid content-length".to_string())?;
        let mut buf = vec![0u8; len];
        if len > 0 {
            stream
                .read_exact(&mut buf)
                .await
                .map_err(|e| format!("read body: {e}"))?;
        }
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        target,
        headers,
        body,
    }))
}

pub async fn read_chunked_body<S>(stream: &mut BufReader<S>) -> Result<Vec<u8>, String>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = stream
            .read_line(&mut size_line)
            .await
            .map_err(|e| format!("read chunk size: {e}"))?;
        if n == 0 {
            break;
        }
        let hex = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("0")
            .trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| format!("bad chunk size: {hex}"))?;
        if sz == 0 {
            let mut trailer = String::new();
            let _ = stream.read_line(&mut trailer).await;
            break;
        }
        let start = out.len();
        out.resize(start + sz, 0);
        stream
            .read_exact(&mut out[start..])
            .await
            .map_err(|e| format!("read chunk data: {e}"))?;
        let mut crlf = [0u8; 2];
        let _ = stream.read_exact(&mut crlf).await;
    }
    Ok(out)
}

pub async fn write_http_response_conn(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> Result<(), String> {
    let conn_hdr = if keep_alive {
        "Connection: keep-alive\r\nKeep-Alive: timeout=30"
    } else {
        "Connection: close"
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
Content-Type: {content_type}\r\n\
Content-Length: {}\r\n\
Access-Control-Allow-Origin: *\r\n\
Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
{conn_hdr}\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .await
        .map_err(|e| format!("write resp hdr: {e}"))?;
    if !body.is_empty() {
        stream
            .write_all(body)
            .await
            .map_err(|e| format!("write resp body: {e}"))?;
    }
    stream.flush().await.map_err(|e| format!("flush: {e}"))
}

pub async fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), String> {
    write_http_response_conn(stream, status, reason, content_type, body, false).await
}

pub async fn http_request(
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout_s: f64,
) -> Result<(u16, Vec<u8>), String> {
    let dur = Duration::from_secs_f64(timeout_s.max(0.5));
    tokio::time::timeout(dur, async {
        let mut last_err = String::new();
        for attempt in 0..2 {
            let (sock, from_pool) = match (attempt, take_pooled(&url.host, url.port)) {
                (0, Some(s)) => (s, true),
                _ => {
                    let s = TcpStream::connect((url.host.as_str(), url.port))
                        .await
                        .map_err(|e| format!("connect {}:{}: {e}", url.host, url.port))?;
                    let _ = s.set_nodelay(true);
                    (s, false)
                }
            };
            match do_http_once(sock, method, url, headers, body).await {
                Ok(res) => return Ok(res),
                Err(e) => {
                    last_err = e;
                    if from_pool && attempt == 0 {
                        // Stale keep-alive socket closed by peer — retry transparently on a fresh socket.
                        continue;
                    }
                    break;
                }
            }
        }
        Err(last_err)
    })
    .await
    .map_err(|_| format!("timeout after {timeout_s:.1}s contacting {}:{}", url.host, url.port))?
}

async fn do_http_once(
    mut sock: TcpStream,
    method: &str,
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Result<(u16, Vec<u8>), String> {
    let mut req = format!(
        "{method} {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n",
        url.path,
        url.host,
        url.port,
        body.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    sock.write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write req hdr: {e}"))?;
    if !body.is_empty() {
        sock.write_all(body)
            .await
            .map_err(|e| format!("write req body: {e}"))?;
    }
    sock.flush().await.map_err(|e| format!("flush req: {e}"))?;

    let mut reader = BufReader::new(sock);
    let mut status_line = String::new();
    let n_st = reader
        .read_line(&mut status_line)
        .await
        .map_err(|e| format!("read status: {e}"))?;
    if n_st == 0 {
        return Err("read status: EOF".to_string());
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(502);
    let is_http11 = status_line.starts_with("HTTP/1.1");

    let mut resp_headers = HashMap::new();
    loop {
        let mut line = String::new();
        let m = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("read resp hdr: {e}"))?;
        if m == 0 {
            break;
        }
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            resp_headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let conn_hdr = resp_headers
        .get("connection")
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or_default();
    let is_chunked = resp_headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let (data, reusable) = if is_chunked {
        (read_chunked_body(&mut reader).await?, is_http11 && !conn_hdr.contains("close"))
    } else if let Some(cl) = resp_headers.get("content-length") {
        let len = cl.parse::<usize>().unwrap_or(0);
        let mut buf = vec![0u8; len];
        if len > 0 {
            reader
                .read_exact(&mut buf)
                .await
                .map_err(|e| format!("read resp body: {e}"))?;
        }
        (buf, is_http11 && !conn_hdr.contains("close"))
    } else {
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf).await;
        (buf, false)
    };

    if reusable && reader.buffer().is_empty() {
        put_pooled(&url.host, url.port, reader.into_inner());
    }
    Ok((status, data))
}

/// Open an upstream SSE POST stream and return `(status, is_chunked, reader)`.
pub async fn open_upstream_sse_post(
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout_s: f64,
) -> Result<(u16, bool, BufReader<TcpStream>), String> {
    let dur = Duration::from_secs_f64(timeout_s.max(5.0));
    let mut sock = tokio::time::timeout(
        Duration::from_secs(10),
        TcpStream::connect((url.host.as_str(), url.port)),
    )
    .await
    .map_err(|_| "upstream connect timeout".to_string())?
    .map_err(|e| format!("connect upstream: {e}"))?;
    let _ = sock.set_nodelay(true);

    let mut req = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Length: {}\r\nConnection: close\r\n",
        url.path,
        url.host,
        url.port,
        body.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    sock.write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write sse hdr: {e}"))?;
    sock.write_all(body)
        .await
        .map_err(|e| format!("write sse body: {e}"))?;
    sock.flush().await.map_err(|e| format!("flush sse: {e}"))?;

    let mut reader = BufReader::new(sock);
    let mut status_line = String::new();
    tokio::time::timeout(dur, reader.read_line(&mut status_line))
        .await
        .map_err(|_| "sse status timeout".to_string())?
        .map_err(|e| format!("read sse status: {e}"))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(502);

    let mut resp_headers = HashMap::new();
    loop {
        let mut line = String::new();
        let m = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("read sse resp hdr: {e}"))?;
        if m == 0 {
            break;
        }
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            resp_headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = resp_headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    Ok((status, is_chunked, reader))
}

/// Read the next raw byte chunk from an open upstream SSE reader.
pub async fn read_next_sse_chunk(
    reader: &mut BufReader<TcpStream>,
    is_chunked: bool,
    dur: Duration,
) -> Result<Option<Vec<u8>>, String> {
    if is_chunked {
        let mut sz_line = String::new();
        let n = tokio::time::timeout(dur, reader.read_line(&mut sz_line))
            .await
            .map_err(|_| "sse chunk timeout".to_string())?
            .map_err(|e| format!("read chunk size: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        let hex = sz_line.trim().split(';').next().unwrap_or("0").trim();
        let sz = usize::from_str_radix(hex, 16).unwrap_or(0);
        if sz == 0 {
            return Ok(None);
        }
        let mut buf = vec![0u8; sz];
        reader
            .read_exact(&mut buf)
            .await
            .map_err(|e| format!("read chunk: {e}"))?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf).await;
        Ok(Some(buf))
    } else {
        let mut buf = [0u8; 4096];
        let n = tokio::time::timeout(dur, reader.read(&mut buf))
            .await
            .map_err(|_| "sse stream timeout".to_string())?
            .map_err(|e| format!("read sse: {e}"))?;
        if n == 0 {
            Ok(None)
        } else {
            Ok(Some(buf[..n].to_vec()))
        }
    }
}

/// Stream an upstream SSE POST directly to `client` with zero buffering.
pub async fn proxy_sse_post(
    url: &ParsedUrl,
    headers: &[(&str, &str)],
    body: &[u8],
    client: &mut TcpStream,
    timeout_s: f64,
) -> Result<(u16, f64, usize), String> {
    let t0 = std::time::Instant::now();
    let dur = Duration::from_secs_f64(timeout_s.max(5.0));
    let (status, is_chunked, mut reader) = open_upstream_sse_post(url, headers, body, timeout_s).await?;
    let resp_hdr = format!(
        "HTTP/1.1 {status} OK\r\n\
Content-Type: text/event-stream; charset=utf-8\r\n\
Cache-Control: no-cache\r\n\
Access-Control-Allow-Origin: *\r\n\
Connection: close\r\n\r\n"
    );
    client
        .write_all(resp_hdr.as_bytes())
        .await
        .map_err(|e| format!("write client sse hdr: {e}"))?;
    client.flush().await.map_err(|e| format!("flush client: {e}"))?;

    let mut ttft_ms = 0.0f64;
    let mut total_bytes = 0usize;
    while let Some(buf) = read_next_sse_chunk(&mut reader, is_chunked, dur).await? {
        if ttft_ms == 0.0 && buf.windows(5).any(|w| w == b"data:") {
            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        total_bytes += buf.len();
        client
            .write_all(&buf)
            .await
            .map_err(|e| format!("write client sse: {e}"))?;
        let _ = client.flush().await;
    }
    Ok((status, ttft_ms, total_bytes))
}
