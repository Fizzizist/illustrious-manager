pub mod auth;
pub mod config;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::config::{McpServerConfig, McpTransportConfig};
    use crate::tools::Tool;
    use crate::types::ContentBlock;
    use async_trait::async_trait;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;
    use tokio::sync::{Mutex, mpsc};

    struct FakeConnection {
        server: String,
        tools: Vec<McpToolSpec>,
        shutdown_calls: Arc<AtomicUsize>,
        shutdown_error: Option<String>,
    }

    impl FakeConnection {
        fn new(
            server: &str,
            tool_name: &str,
            shutdown_calls: Arc<AtomicUsize>,
            shutdown_error: Option<&str>,
        ) -> Self {
            Self {
                server: server.to_string(),
                tools: vec![McpToolSpec {
                    name: tool_name.to_string(),
                    description: Some(format!("Fake tool {tool_name}")),
                    input_schema: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "msg": { "type": "string" }
                        }
                    }),
                }],
                shutdown_calls,
                shutdown_error: shutdown_error.map(str::to_string),
            }
        }
    }

    #[async_trait]
    impl McpConnection for FakeConnection {
        fn server_name(&self) -> &str {
            &self.server
        }

        async fn list_tools(&self) -> anyhow::Result<Vec<McpToolSpec>> {
            Ok(self.tools.clone())
        }

        async fn call_tool(
            &self,
            name: &str,
            arguments: serde_json::Value,
        ) -> anyhow::Result<McpCallResult> {
            let msg = arguments
                .get("msg")
                .and_then(|v| v.as_str())
                .unwrap_or("none");
            Ok(McpCallResult {
                content: vec![McpContent::Text(format!("{}:{name}:{msg}", self.server))],
                is_error: false,
            })
        }

        async fn shutdown(&self) -> anyhow::Result<()> {
            self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(err) = &self.shutdown_error {
                anyhow::bail!("{err}");
            }
            Ok(())
        }
    }

    struct HttpRequest {
        method: String,
        target: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    async fn read_http_request<R: AsyncBufReadExt + AsyncReadExt + Unpin>(
        reader: &mut R,
    ) -> std::io::Result<Option<HttpRequest>> {
        let mut request_line = String::new();
        let n = reader.read_line(&mut request_line).await?;
        if n == 0 {
            return Ok(None);
        }
        let mut parts = request_line.trim_end_matches(['\r', '\n']).splitn(3, ' ');
        let method = parts.next().unwrap_or_default().to_string();
        let target = parts.next().unwrap_or_default().to_string();

        let mut headers = HashMap::new();
        loop {
            let mut line = String::new();
            let read = reader.read_line(&mut line).await?;
            if read == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }

        let body = if headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
        {
            let mut decoded = Vec::new();
            loop {
                let mut size_line = String::new();
                reader.read_line(&mut size_line).await?;
                let hex = size_line.trim().split(';').next().unwrap_or("0").trim();
                let chunk_len = usize::from_str_radix(hex, 16).unwrap_or(0);
                if chunk_len == 0 {
                    let mut trail = String::new();
                    reader.read_line(&mut trail).await?;
                    break;
                }
                let mut chunk = vec![0u8; chunk_len];
                reader.read_exact(&mut chunk).await?;
                decoded.extend_from_slice(&chunk);
                let mut crlf = [0u8; 2];
                reader.read_exact(&mut crlf).await?;
            }
            decoded
        } else if let Some(len) = headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok())
        {
            let mut buf = vec![0u8; len];
            reader.read_exact(&mut buf).await?;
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

    async fn write_http_response<W: AsyncWriteExt + Unpin>(
        writer: &mut W,
        status: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> std::io::Result<()> {
        let mut head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n", body.len());
        for (k, v) in extra_headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str("\r\n");
        writer.write_all(head.as_bytes()).await?;
        writer.write_all(body).await?;
        writer.flush().await
    }

    fn find_tool<'a>(tools: &'a [Box<dyn Tool>], name: &str) -> &'a dyn Tool {
        tools
            .iter()
            .find(|t| t.name() == name)
            .unwrap_or_else(|| panic!("expected tool '{name}' to be registered"))
            .as_ref()
    }

    #[tokio::test]
    async fn manager_connects_healthy_servers_concurrently() {
        let mut servers = BTreeMap::new();
        for name in ["srv_a", "srv_b", "srv_c"] {
            servers.insert(
                name.to_string(),
                McpServerConfig {
                    transport: McpTransportConfig::Stdio {
                        command: "unused".to_string(),
                        args: vec![],
                        env: Default::default(),
                    },
                    timeout_secs: Some(5),
                    oauth: None,
                },
            );
        }

        let start = Instant::now();
        let manager = McpManager::connect_all_with(&servers, |name, _cfg| async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let conn: Arc<dyn McpConnection> = Arc::new(FakeConnection::new(
                &name,
                "ping",
                Arc::new(AtomicUsize::new(0)),
                None,
            ));
            Ok(conn)
        })
        .await;
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_millis(350),
            "expected concurrent connection under 350ms, took {elapsed:?}"
        );

        let mut connected = manager.connected_servers();
        connected.sort();
        assert_eq!(connected, vec!["srv_a", "srv_b", "srv_c"]);

        let tools = manager.tools();
        assert_eq!(tools.len(), 3);
        let tool_a = find_tool(&tools, "mcp__srv_a__ping");
        let out = tool_a
            .execute(serde_json::json!({"msg": "hi"}))
            .await
            .expect("fake tool should execute");
        assert!(!out.is_error);
        assert_eq!(
            out.content,
            vec![ContentBlock::Text("srv_a:ping:hi".to_string())]
        );
    }

    #[tokio::test]
    async fn manager_skips_failing_and_timed_out_servers() {
        let mut servers = BTreeMap::new();
        for name in ["healthy_a", "healthy_b", "failing"] {
            servers.insert(
                name.to_string(),
                McpServerConfig {
                    transport: McpTransportConfig::Stdio {
                        command: "unused".to_string(),
                        args: vec![],
                        env: Default::default(),
                    },
                    timeout_secs: Some(5),
                    oauth: None,
                },
            );
        }
        servers.insert(
            "hanging".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::Stdio {
                    command: "unused".to_string(),
                    args: vec![],
                    env: Default::default(),
                },
                timeout_secs: Some(1),
                oauth: None,
            },
        );

        let start = Instant::now();
        let manager = McpManager::connect_all_with(&servers, |name, _cfg| async move {
            match name.as_str() {
                "healthy_a" => {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    let conn: Arc<dyn McpConnection> = Arc::new(FakeConnection::new(
                        "healthy_a",
                        "alpha",
                        Arc::new(AtomicUsize::new(0)),
                        None,
                    ));
                    Ok(conn)
                }
                "healthy_b" => {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    let conn: Arc<dyn McpConnection> = Arc::new(FakeConnection::new(
                        "healthy_b",
                        "beta",
                        Arc::new(AtomicUsize::new(0)),
                        None,
                    ));
                    Ok(conn)
                }
                "failing" => anyhow::bail!("connection refused"),
                "hanging" => {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    let conn: Arc<dyn McpConnection> = Arc::new(FakeConnection::new(
                        "hanging",
                        "never",
                        Arc::new(AtomicUsize::new(0)),
                        None,
                    ));
                    Ok(conn)
                }
                other => anyhow::bail!("unexpected server {other}"),
            }
        })
        .await;
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_secs(2),
            "expected timeout to bound startup under 2s, took {elapsed:?}"
        );

        let mut connected = manager.connected_servers();
        connected.sort();
        assert_eq!(connected, vec!["healthy_a", "healthy_b"]);

        let tools = manager.tools();
        let mut tool_names: Vec<String> = tools.iter().map(|t| t.name().to_string()).collect();
        tool_names.sort();
        assert_eq!(
            tool_names,
            vec!["mcp__healthy_a__alpha", "mcp__healthy_b__beta"]
        );
    }

    #[tokio::test]
    async fn manager_shutdown_calls_all_connections_even_when_one_errors() {
        let count1 = Arc::new(AtomicUsize::new(0));
        let count2 = Arc::new(AtomicUsize::new(0));
        let count3 = Arc::new(AtomicUsize::new(0));

        let mut servers = BTreeMap::new();
        for name in ["srv1", "srv2", "srv3"] {
            servers.insert(
                name.to_string(),
                McpServerConfig {
                    transport: McpTransportConfig::Stdio {
                        command: "unused".to_string(),
                        args: vec![],
                        env: Default::default(),
                    },
                    timeout_secs: Some(5),
                    oauth: None,
                },
            );
        }

        let c1 = Arc::clone(&count1);
        let c2 = Arc::clone(&count2);
        let c3 = Arc::clone(&count3);

        let manager = McpManager::connect_all_with(&servers, move |name, _cfg| {
            let c1 = Arc::clone(&c1);
            let c2 = Arc::clone(&c2);
            let c3 = Arc::clone(&c3);
            async move {
                let conn: Arc<dyn McpConnection> = match name.as_str() {
                    "srv1" => Arc::new(FakeConnection::new("srv1", "t1", c1, None)),
                    "srv2" => {
                        Arc::new(FakeConnection::new("srv2", "t2", c2, Some("shutdown boom")))
                    }
                    "srv3" => Arc::new(FakeConnection::new("srv3", "t3", c3, None)),
                    other => anyhow::bail!("unexpected {other}"),
                };
                Ok(conn)
            }
        })
        .await;

        manager.shutdown().await;

        assert_eq!(count1.load(Ordering::SeqCst), 1);
        assert_eq!(count2.load(Ordering::SeqCst), 1);
        assert_eq!(count3.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stdio_transport_discovers_calls_tool_and_terminates_child_on_shutdown() {
        let dir = tempfile::TempDir::new().expect("create temp dir");
        let pid_file = dir.path().join("child.pid");

        let python_script = r#"
import json, os, sys

with open(sys.argv[1], "w") as f:
    f.write(str(os.getpid()))
    f.flush()

sys.stderr.write("child-stderr-noise\n")
sys.stderr.flush()

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        continue
    if method == "server/discover":
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}
    elif method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-11-25",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-stdio", "version": "1.0"}
            }
        }
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [{
                    "name": "echo",
                    "description": "Echo input message",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"msg": {"type": "string"}}
                    }
                }]
            }
        }
    elif method == "tools/call":
        val = msg.get("params", {}).get("arguments", {}).get("msg", "")
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": f"echoed: {val}"}],
                "isError": False
            }
        }
    elif method == "ping":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

        let mut servers = BTreeMap::new();
        servers.insert(
            "mock_stdio".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::Stdio {
                    command: "python3".to_string(),
                    args: vec![
                        "-u".to_string(),
                        "-c".to_string(),
                        python_script.to_string(),
                        pid_file.to_string_lossy().to_string(),
                    ],
                    env: Default::default(),
                },
                timeout_secs: Some(5),
                oauth: None,
            },
        );

        let manager = McpManager::connect_all(&servers).await;
        assert_eq!(manager.connected_servers(), vec!["mock_stdio"]);

        let tools = manager.tools();
        let echo = find_tool(&tools, "mcp__mock_stdio__echo");
        let result = echo
            .execute(serde_json::json!({"msg": "hello"}))
            .await
            .expect("echo tool should succeed");

        assert!(!result.is_error);
        assert_eq!(
            result.content,
            vec![ContentBlock::Text("echoed: hello".to_string())]
        );

        let pid_str = std::fs::read_to_string(&pid_file).expect("child pid file should exist");
        let pid: i32 = pid_str.trim().parse().expect("valid child pid");

        manager.shutdown().await;

        #[cfg(unix)]
        {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
                if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "stdio child process (pid {pid}) still alive after shutdown"
                );
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }
    }

    #[tokio::test]
    async fn streamable_http_2025_11_25_connects_sends_custom_header_and_calls_tool() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind tcp listener");
        let addr = listener.local_addr().expect("local addr");

        let observed_headers = Arc::new(Mutex::new(Vec::<HashMap<String, String>>::new()));
        let headers_clone = Arc::clone(&observed_headers);

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let headers_log = Arc::clone(&headers_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    while let Ok(Some(req)) = read_http_request(&mut reader).await {
                        headers_log.lock().await.push(req.headers.clone());

                        if req.method == "GET" {
                            let _ = write_http_response(
                                &mut write_half,
                                "405 Method Not Allowed",
                                &[],
                                b"",
                            )
                            .await;
                            continue;
                        }
                        if req.method == "DELETE" {
                            let _ = write_http_response(&mut write_half, "200 OK", &[], b"").await;
                            continue;
                        }

                        let body_json: serde_json::Value =
                            serde_json::from_slice(&req.body).expect("valid json-rpc request");
                        let method = body_json
                            .get("method")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let id = body_json.get("id").cloned();

                        if id.is_none() {
                            let _ = write_http_response(&mut write_half, "202 Accepted", &[], b"")
                                .await;
                            continue;
                        }

                        let (extra, resp_json) = match method {
                            "server/discover" => (
                                vec![],
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": {"code": -32601, "message": "Method not found"}
                                }),
                            ),
                            "initialize" => (
                                vec![("Mcp-Session-Id", "sess-123")],
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "protocolVersion": "2025-11-25",
                                        "capabilities": {"tools": {}},
                                        "serverInfo": {"name": "http25", "version": "1.0"}
                                    }
                                }),
                            ),
                            "tools/list" => (
                                vec![],
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "ping",
                                            "description": "Ping 2025",
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {"val": {"type": "string"}}
                                            }
                                        }]
                                    }
                                }),
                            ),
                            "tools/call" => {
                                let val = body_json["params"]["arguments"]["val"]
                                    .as_str()
                                    .unwrap_or("");
                                (
                                    vec![],
                                    serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "content": [{"type": "text", "text": format!("pong25: {val}")}],
                                            "isError": false
                                        }
                                    }),
                                )
                            }
                            _ => (
                                vec![],
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": {"code": -32601, "message": "Method not found"}
                                }),
                            ),
                        };

                        let mut all_headers = vec![("Content-Type", "application/json")];
                        all_headers.extend(extra);
                        let payload = serde_json::to_vec(&resp_json).expect("serialize response");
                        let _ =
                            write_http_response(&mut write_half, "200 OK", &all_headers, &payload)
                                .await;
                    }
                });
            }
        });

        let mut servers = BTreeMap::new();
        servers.insert(
            "http25".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::StreamableHttp {
                    url: format!("http://{addr}/mcp"),
                    headers: [(
                        "X-Custom-Auth".to_string(),
                        "custom-header-token".to_string(),
                    )]
                    .into_iter()
                    .collect(),
                },
                timeout_secs: Some(5),
                oauth: None,
            },
        );

        let manager = McpManager::connect_all(&servers).await;
        assert_eq!(manager.connected_servers(), vec!["http25"]);

        let tools = manager.tools();
        let ping = find_tool(&tools, "mcp__http25__ping");
        let res = ping
            .execute(serde_json::json!({"val": "abc"}))
            .await
            .expect("http25 ping should succeed");
        assert!(!res.is_error);
        assert_eq!(
            res.content,
            vec![ContentBlock::Text("pong25: abc".to_string())]
        );

        let recorded = observed_headers.lock().await;
        assert!(!recorded.is_empty());
        for h in recorded.iter() {
            assert_eq!(
                h.get("x-custom-auth").map(String::as_str),
                Some("custom-header-token")
            );
        }
        drop(recorded);

        manager.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn streamable_http_2026_07_28_discovers_statelessly_and_calls_tool() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind tcp listener");
        let addr = listener.local_addr().expect("local addr");

        let observed_headers = Arc::new(Mutex::new(Vec::<HashMap<String, String>>::new()));
        let headers_clone = Arc::clone(&observed_headers);

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let headers_log = Arc::clone(&headers_clone);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    while let Ok(Some(req)) = read_http_request(&mut reader).await {
                        headers_log.lock().await.push(req.headers.clone());

                        if req.method == "GET" {
                            let _ = write_http_response(
                                &mut write_half,
                                "405 Method Not Allowed",
                                &[],
                                b"",
                            )
                            .await;
                            continue;
                        }
                        if req.method == "DELETE" {
                            let _ = write_http_response(&mut write_half, "200 OK", &[], b"").await;
                            continue;
                        }

                        let body_json: serde_json::Value =
                            serde_json::from_slice(&req.body).expect("valid json-rpc request");
                        let method = body_json
                            .get("method")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let id = body_json.get("id").cloned();

                        if id.is_none() {
                            let _ = write_http_response(&mut write_half, "202 Accepted", &[], b"")
                                .await;
                            continue;
                        }

                        let resp_json = match method {
                            "server/discover" => serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2026-07-28",
                                    "capabilities": {"tools": {}},
                                    "serverInfo": {"name": "http26", "version": "1.0"}
                                }
                            }),
                            "tools/list" => serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "ping",
                                        "description": "Ping 2026",
                                        "inputSchema": {
                                            "type": "object",
                                            "properties": {"val": {"type": "string"}}
                                        }
                                    }]
                                }
                            }),
                            "tools/call" => {
                                let val = body_json["params"]["arguments"]["val"]
                                    .as_str()
                                    .unwrap_or("");
                                serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "content": [{"type": "text", "text": format!("pong26: {val}")}],
                                        "isError": false
                                    }
                                })
                            }
                            _ => serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {"code": -32601, "message": "Method not found"}
                            }),
                        };

                        let payload = serde_json::to_vec(&resp_json).expect("serialize response");
                        let _ = write_http_response(
                            &mut write_half,
                            "200 OK",
                            &[("Content-Type", "application/json")],
                            &payload,
                        )
                        .await;
                    }
                });
            }
        });

        let mut servers = BTreeMap::new();
        servers.insert(
            "http26".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::StreamableHttp {
                    url: format!("http://{addr}/mcp"),
                    headers: [("X-Api-Key".to_string(), "v26-key".to_string())]
                        .into_iter()
                        .collect(),
                },
                timeout_secs: Some(5),
                oauth: None,
            },
        );

        let manager = McpManager::connect_all(&servers).await;
        assert_eq!(manager.connected_servers(), vec!["http26"]);

        let tools = manager.tools();
        let ping = find_tool(&tools, "mcp__http26__ping");
        let res = ping
            .execute(serde_json::json!({"val": "xyz"}))
            .await
            .expect("http26 ping should succeed");
        assert!(!res.is_error);
        assert_eq!(
            res.content,
            vec![ContentBlock::Text("pong26: xyz".to_string())]
        );

        let recorded = observed_headers.lock().await;
        assert!(!recorded.is_empty());
        for h in recorded.iter() {
            assert_eq!(h.get("x-api-key").map(String::as_str), Some("v26-key"));
        }
        drop(recorded);

        manager.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn legacy_sse_2024_11_05_connects_sends_custom_header_and_calls_tool() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind tcp listener");
        let addr = listener.local_addr().expect("local addr");

        let observed_headers = Arc::new(Mutex::new(Vec::<HashMap<String, String>>::new()));
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<String>();
        let sse_rx = Arc::new(Mutex::new(Some(sse_rx)));

        let headers_clone = Arc::clone(&observed_headers);
        let sse_rx_clone = Arc::clone(&sse_rx);

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let headers_log = Arc::clone(&headers_clone);
                let sse_tx = sse_tx.clone();
                let sse_rx_holder = Arc::clone(&sse_rx_clone);

                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);

                    while let Ok(Some(req)) = read_http_request(&mut reader).await {
                        headers_log.lock().await.push(req.headers.clone());

                        if req.method == "GET" && req.target.starts_with("/sse") {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\nevent: endpoint\ndata: /messages?sessionId=s1\n\n";
                            if write_half.write_all(head.as_bytes()).await.is_err() {
                                break;
                            }
                            if write_half.flush().await.is_err() {
                                break;
                            }

                            let mut rx = sse_rx_holder
                                .lock()
                                .await
                                .take()
                                .expect("single SSE client expected");
                            while let Some(msg) = rx.recv().await {
                                let frame = format!("event: message\ndata: {msg}\n\n");
                                if write_half.write_all(frame.as_bytes()).await.is_err() {
                                    break;
                                }
                                if write_half.flush().await.is_err() {
                                    break;
                                }
                            }
                            break;
                        } else if req.method == "POST" && req.target == "/messages?sessionId=s1" {
                            let body_json: serde_json::Value =
                                serde_json::from_slice(&req.body).expect("valid json-rpc request");
                            let method = body_json
                                .get("method")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default();
                            let id = body_json.get("id").cloned();

                            if let Some(id) = id {
                                let resp_json = match method {
                                    "server/discover" => serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": {"code": -32601, "message": "Method not found"}
                                    }),
                                    "initialize" => serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "protocolVersion": "2024-11-05",
                                            "capabilities": {"tools": {}},
                                            "serverInfo": {"name": "legacy", "version": "1.0"}
                                        }
                                    }),
                                    "tools/list" => serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "result": {
                                            "tools": [{
                                                "name": "ping",
                                                "description": "Legacy SSE ping",
                                                "inputSchema": {
                                                    "type": "object",
                                                    "properties": {"val": {"type": "string"}}
                                                }
                                            }]
                                        }
                                    }),
                                    "tools/call" => {
                                        let val = body_json["params"]["arguments"]["val"]
                                            .as_str()
                                            .unwrap_or("");
                                        serde_json::json!({
                                            "jsonrpc": "2.0",
                                            "id": id,
                                            "result": {
                                                "content": [{"type": "text", "text": format!("pong-sse: {val}")}],
                                                "isError": false
                                            }
                                        })
                                    }
                                    _ => serde_json::json!({
                                        "jsonrpc": "2.0",
                                        "id": id,
                                        "error": {"code": -32601, "message": "Method not found"}
                                    }),
                                };
                                let serialized =
                                    serde_json::to_string(&resp_json).expect("serialize");
                                let _ = sse_tx.send(serialized);
                            }

                            let _ = write_http_response(&mut write_half, "202 Accepted", &[], b"")
                                .await;
                        } else {
                            let _ = write_http_response(&mut write_half, "404 Not Found", &[], b"")
                                .await;
                        }
                    }
                });
            }
        });

        let mut servers = BTreeMap::new();
        servers.insert(
            "legacy".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::Sse {
                    url: format!("http://{addr}/sse"),
                    headers: [("X-Legacy-Token".to_string(), "sse-secret".to_string())]
                        .into_iter()
                        .collect(),
                },
                timeout_secs: Some(5),
                oauth: None,
            },
        );

        let manager = McpManager::connect_all(&servers).await;
        assert_eq!(manager.connected_servers(), vec!["legacy"]);

        let tools = manager.tools();
        let ping = find_tool(&tools, "mcp__legacy__ping");
        let res = ping
            .execute(serde_json::json!({"val": "legacy-ok"}))
            .await
            .expect("legacy ping should succeed");
        assert!(!res.is_error);
        assert_eq!(
            res.content,
            vec![ContentBlock::Text("pong-sse: legacy-ok".to_string())]
        );

        let recorded = observed_headers.lock().await;
        assert!(
            recorded.len() >= 2,
            "expected headers from both GET /sse and POST /messages"
        );
        for h in recorded.iter() {
            assert_eq!(
                h.get("x-legacy-token").map(String::as_str),
                Some("sse-secret")
            );
        }
        drop(recorded);

        manager.shutdown().await;
        server_task.abort();
    }
}
