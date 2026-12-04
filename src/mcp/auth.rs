#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::McpManager;
    use crate::mcp::config::{McpOAuthConfig, McpServerConfig, McpTransportConfig};
    use crate::types::ContentBlock;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;
    use tokio::sync::Mutex;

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

    #[tokio::test]
    async fn file_credential_store_load_save_overwrite_and_clear() {
        let dir = tempfile::TempDir::new().expect("create temp dir");
        let store = FileCredentialStore::new(dir.path().to_path_buf(), "test_srv");

        assert!(
            store.load().await.expect("load empty").is_none(),
            "empty store should return None"
        );

        let creds1 = StoredOAuthCredentials {
            client_id: "client-1".to_string(),
            access_token: "token-1".to_string(),
            refresh_token: Some("refresh-1".to_string()),
            token_type: "Bearer".to_string(),
            expires_at: Some(1_800_000_000),
            scopes: vec!["mcp:read".to_string(), "mcp:write".to_string()],
        };
        store.save(&creds1).await.expect("save creds1");

        let loaded1 = store
            .load()
            .await
            .expect("load creds1")
            .expect("creds1 should exist");
        assert_eq!(loaded1.client_id, creds1.client_id);
        assert_eq!(loaded1.access_token, creds1.access_token);
        assert_eq!(loaded1.refresh_token, creds1.refresh_token);
        assert_eq!(loaded1.token_type, creds1.token_type);
        assert_eq!(loaded1.expires_at, creds1.expires_at);
        assert_eq!(loaded1.scopes, creds1.scopes);

        let creds2 = StoredOAuthCredentials {
            client_id: "client-2".to_string(),
            access_token: "token-2".to_string(),
            refresh_token: None,
            token_type: "Bearer".to_string(),
            expires_at: None,
            scopes: vec!["mcp:tools".to_string()],
        };
        store.save(&creds2).await.expect("overwrite with creds2");

        let loaded2 = store
            .load()
            .await
            .expect("load creds2")
            .expect("creds2 should exist");
        assert_eq!(loaded2.client_id, creds2.client_id);
        assert_eq!(loaded2.access_token, creds2.access_token);
        assert_eq!(loaded2.refresh_token, creds2.refresh_token);
        assert_eq!(loaded2.token_type, creds2.token_type);
        assert_eq!(loaded2.expires_at, creds2.expires_at);
        assert_eq!(loaded2.scopes, creds2.scopes);

        store.clear().await.expect("clear existing credentials");
        assert!(
            store.load().await.expect("load after clear").is_none(),
            "cleared store should return None"
        );

        store
            .clear()
            .await
            .expect("clearing already empty store should succeed");
    }

    #[tokio::test]
    async fn oauth_401_triggers_refresh_and_persists_new_token() {
        let token_dir = tempfile::TempDir::new().expect("create token dir");
        let seed_store = FileCredentialStore::new(token_dir.path().to_path_buf(), "oauth_srv");
        seed_store
            .save(&StoredOAuthCredentials {
                client_id: "test-client".to_string(),
                access_token: "expired-token".to_string(),
                refresh_token: Some("valid-refresh".to_string()),
                token_type: "Bearer".to_string(),
                expires_at: None,
                scopes: vec!["mcp:tools".to_string()],
            })
            .await
            .expect("seed initial credentials");

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind tcp listener");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");

        let event_log = Arc::new(Mutex::new(Vec::<String>::new()));
        let event_log_clone = Arc::clone(&event_log);
        let base_url_clone = base_url.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let events = Arc::clone(&event_log_clone);
                let base = base_url_clone.clone();

                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);

                    while let Ok(Some(req)) = read_http_request(&mut reader).await {
                        if req.method == "GET"
                            && req
                                .target
                                .starts_with("/.well-known/oauth-protected-resource")
                        {
                            let body = serde_json::to_vec(&serde_json::json!({
                                "resource": format!("{base}/mcp"),
                                "authorization_servers": [base],
                            }))
                            .expect("serialize protected resource metadata");
                            let _ = write_http_response(
                                &mut write_half,
                                "200 OK",
                                &[("Content-Type", "application/json")],
                                &body,
                            )
                            .await;
                            continue;
                        }

                        if req.method == "GET"
                            && (req
                                .target
                                .starts_with("/.well-known/oauth-authorization-server")
                                || req.target.starts_with("/.well-known/openid-configuration"))
                        {
                            let body = serde_json::to_vec(&serde_json::json!({
                                "issuer": base,
                                "authorization_endpoint": format!("{base}/oauth/authorize"),
                                "token_endpoint": format!("{base}/oauth/token"),
                                "response_types_supported": ["code"],
                                "grant_types_supported": ["authorization_code", "refresh_token"],
                                "token_endpoint_auth_methods_supported": ["none", "client_secret_post"],
                            }))
                            .expect("serialize authorization server metadata");
                            let _ = write_http_response(
                                &mut write_half,
                                "200 OK",
                                &[("Content-Type", "application/json")],
                                &body,
                            )
                            .await;
                            continue;
                        }

                        if req.method == "POST" && req.target == "/oauth/token" {
                            let body_str = String::from_utf8_lossy(&req.body);
                            assert!(
                                body_str.contains("refresh_token=valid-refresh"),
                                "expected refresh_token=valid-refresh in token request, got: {body_str}"
                            );
                            events.lock().await.push("oauth:refresh".to_string());

                            let body = serde_json::to_vec(&serde_json::json!({
                                "access_token": "fresh-token",
                                "token_type": "Bearer",
                                "refresh_token": "rotated-refresh",
                                "expires_in": 3600,
                            }))
                            .expect("serialize token response");
                            let _ = write_http_response(
                                &mut write_half,
                                "200 OK",
                                &[("Content-Type", "application/json")],
                                &body,
                            )
                            .await;
                            continue;
                        }

                        if req.target == "/mcp" {
                            let auth = req.headers.get("authorization").map(String::as_str);
                            if auth != Some("Bearer fresh-token") {
                                if auth == Some("Bearer expired-token") {
                                    events.lock().await.push("mcp:expired".to_string());
                                } else {
                                    events.lock().await.push("mcp:unauthorized".to_string());
                                }
                                let www_auth = format!(
                                    "Bearer resource_metadata=\"{base}/.well-known/oauth-protected-resource\""
                                );
                                let _ = write_http_response(
                                    &mut write_half,
                                    "401 Unauthorized",
                                    &[("WWW-Authenticate", &www_auth)],
                                    b"",
                                )
                                .await;
                                continue;
                            }

                            events.lock().await.push("mcp:fresh".to_string());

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
                                let _ =
                                    write_http_response(&mut write_half, "200 OK", &[], b"").await;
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
                                let _ =
                                    write_http_response(&mut write_half, "202 Accepted", &[], b"")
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
                                        "serverInfo": {"name": "oauth_srv", "version": "1.0"}
                                    }
                                }),
                                "initialize" => serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "protocolVersion": "2025-11-25",
                                        "capabilities": {"tools": {}},
                                        "serverInfo": {"name": "oauth_srv", "version": "1.0"}
                                    }
                                }),
                                "tools/list" => serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "ping",
                                            "description": "OAuth-protected ping",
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
                                            "content": [{"type": "text", "text": format!("oauth-pong: {val}")}],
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

                            let payload =
                                serde_json::to_vec(&resp_json).expect("serialize response");
                            let _ = write_http_response(
                                &mut write_half,
                                "200 OK",
                                &[("Content-Type", "application/json")],
                                &payload,
                            )
                            .await;
                            continue;
                        }

                        let _ =
                            write_http_response(&mut write_half, "404 Not Found", &[], b"").await;
                    }
                });
            }
        });

        let mut servers = BTreeMap::new();
        servers.insert(
            "oauth_srv".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::StreamableHttp {
                    url: format!("{base_url}/mcp"),
                    headers: Default::default(),
                },
                timeout_secs: Some(5),
                oauth: Some(McpOAuthConfig {
                    client_id: Some("test-client".to_string()),
                    client_secret: None,
                    scopes: vec!["mcp:tools".to_string()],
                    grant_type: None,
                }),
            },
        );

        let manager =
            McpManager::connect_all_with_token_dir(&servers, token_dir.path().to_path_buf()).await;
        assert_eq!(manager.connected_servers(), vec!["oauth_srv"]);

        let tools = manager.tools();
        let ping = tools
            .iter()
            .find(|t| t.name() == "mcp__oauth_srv__ping")
            .expect("oauth ping tool should be registered");
        let res = ping
            .execute(serde_json::json!({"val": "ok"}))
            .await
            .expect("oauth ping should succeed");
        assert!(!res.is_error);
        assert_eq!(
            res.content,
            vec![ContentBlock::Text("oauth-pong: ok".to_string())]
        );

        let events = event_log.lock().await;
        let expired_idx = events
            .iter()
            .position(|e| e == "mcp:expired")
            .expect("expected initial request with expired-token");
        let refresh_idx = events
            .iter()
            .position(|e| e == "oauth:refresh")
            .expect("expected token refresh request");
        let fresh_idx = events
            .iter()
            .position(|e| e == "mcp:fresh")
            .expect("expected retry request with fresh-token");
        assert!(
            expired_idx < refresh_idx && refresh_idx < fresh_idx,
            "expected order mcp:expired -> oauth:refresh -> mcp:fresh, got: {events:?}"
        );
        drop(events);

        let updated = FileCredentialStore::new(token_dir.path().to_path_buf(), "oauth_srv")
            .load()
            .await
            .expect("load updated credentials")
            .expect("updated credentials should be persisted");
        assert_eq!(updated.access_token, "fresh-token");
        assert_eq!(updated.refresh_token.as_deref(), Some("rotated-refresh"));

        manager.shutdown().await;
        server_task.abort();
    }
}
