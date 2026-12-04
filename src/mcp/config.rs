#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn stdio_server(command: &str) -> McpServerConfig {
        McpServerConfig {
            transport: McpTransportConfig::Stdio {
                command: command.to_string(),
                args: Vec::new(),
                env: BTreeMap::new(),
            },
            timeout_secs: None,
            oauth: None,
        }
    }

    fn http_server(url: &str) -> McpServerConfig {
        McpServerConfig {
            transport: McpTransportConfig::StreamableHttp {
                url: url.to_string(),
                headers: BTreeMap::new(),
            },
            timeout_secs: None,
            oauth: None,
        }
    }

    fn sse_server(url: &str) -> McpServerConfig {
        McpServerConfig {
            transport: McpTransportConfig::Sse {
                url: url.to_string(),
                headers: BTreeMap::new(),
            },
            timeout_secs: None,
            oauth: None,
        }
    }

    #[test]
    fn default_timeout_constant_is_30_secs() {
        assert_eq!(DEFAULT_MCP_TIMEOUT_SECS, 30);
    }

    #[test]
    fn parse_mcp_json_supports_stdio_http_streamable_http_and_sse() {
        let json = r#"{
            "mcpServers": {
                "stdio_omitted_type": {
                    "command": "node",
                    "args": ["index.js", "--port", "3000"],
                    "env": {
                        "NODE_ENV": "production",
                        "TOKEN": "abc"
                    }
                },
                "stdio_explicit": {
                    "type": "stdio",
                    "command": "python3",
                    "timeout_secs": 45
                },
                "http_alias": {
                    "type": "http",
                    "url": "https://mcp.example.com/v1",
                    "headers": {
                        "Authorization": "Bearer tok-1"
                    },
                    "oauth": {
                        "client_id": "client-a",
                        "client_secret": "secret-a",
                        "grant_type": "client_credentials"
                    }
                },
                "http_explicit": {
                    "type": "streamable_http",
                    "url": "https://stream.example.com/mcp",
                    "headers": {
                        "X-Custom": "yes"
                    },
                    "oauth": {
                        "client_id": "client-b",
                        "scopes": ["read", "write"]
                    }
                },
                "sse_server": {
                    "type": "sse",
                    "url": "http://localhost:8080/sse",
                    "headers": {
                        "X-Sse-Header": "sse-val"
                    }
                }
            }
        }"#;

        let servers = parse_mcp_json(json).expect("valid .mcp.json should parse");
        assert_eq!(servers.len(), 5);

        let omitted = servers
            .get("stdio_omitted_type")
            .expect("stdio_omitted_type present");
        assert_eq!(omitted.timeout_secs, None);
        assert!(omitted.oauth.is_none());
        match &omitted.transport {
            McpTransportConfig::Stdio { command, args, env } => {
                assert_eq!(command, "node");
                assert_eq!(args, &vec!["index.js", "--port", "3000"]);
                assert_eq!(env.get("NODE_ENV").map(String::as_str), Some("production"));
                assert_eq!(env.get("TOKEN").map(String::as_str), Some("abc"));
            }
            other => panic!("expected Stdio transport, got {other:?}"),
        }

        let explicit = servers
            .get("stdio_explicit")
            .expect("stdio_explicit present");
        assert_eq!(explicit.timeout_secs, Some(45));
        match &explicit.transport {
            McpTransportConfig::Stdio { command, args, env } => {
                assert_eq!(command, "python3");
                assert!(args.is_empty());
                assert!(env.is_empty());
            }
            other => panic!("expected Stdio transport, got {other:?}"),
        }

        let http_alias = servers.get("http_alias").expect("http_alias present");
        match &http_alias.transport {
            McpTransportConfig::StreamableHttp { url, headers } => {
                assert_eq!(url, "https://mcp.example.com/v1");
                assert_eq!(
                    headers.get("Authorization").map(String::as_str),
                    Some("Bearer tok-1")
                );
            }
            other => panic!("expected StreamableHttp transport for 'http', got {other:?}"),
        }
        let oauth_a = http_alias.oauth.as_ref().expect("oauth present");
        assert_eq!(oauth_a.client_id.as_deref(), Some("client-a"));
        assert_eq!(oauth_a.client_secret.as_deref(), Some("secret-a"));
        assert_eq!(oauth_a.grant_type.as_deref(), Some("client_credentials"));
        assert!(oauth_a.scopes.is_empty());

        let http_explicit = servers.get("http_explicit").expect("http_explicit present");
        match &http_explicit.transport {
            McpTransportConfig::StreamableHttp { url, headers } => {
                assert_eq!(url, "https://stream.example.com/mcp");
                assert_eq!(headers.get("X-Custom").map(String::as_str), Some("yes"));
            }
            other => panic!("expected StreamableHttp transport, got {other:?}"),
        }
        let oauth_b = http_explicit.oauth.as_ref().expect("oauth present");
        assert_eq!(oauth_b.client_id.as_deref(), Some("client-b"));
        assert_eq!(oauth_b.client_secret, None);
        assert_eq!(oauth_b.scopes, vec!["read", "write"]);
        assert_eq!(oauth_b.grant_type, None);

        let sse = servers.get("sse_server").expect("sse_server present");
        match &sse.transport {
            McpTransportConfig::Sse { url, headers } => {
                assert_eq!(url, "http://localhost:8080/sse");
                assert_eq!(
                    headers.get("X-Sse-Header").map(String::as_str),
                    Some("sse-val")
                );
            }
            other => panic!("expected Sse transport, got {other:?}"),
        }
    }

    #[test]
    fn validate_mcp_servers_rejects_empty_and_whitespace_commands() {
        for bad_cmd in ["", "   ", "\t\n"] {
            let mut servers = BTreeMap::new();
            servers.insert("bad_stdio".to_string(), stdio_server(bad_cmd));
            let res = validate_mcp_servers(&servers);
            assert!(
                res.is_err(),
                "expected empty/whitespace command {bad_cmd:?} to fail validation"
            );
        }
    }

    #[test]
    fn validate_mcp_servers_rejects_non_http_urls_for_http_and_sse() {
        for bad_url in [
            "",
            "ftp://example.com/mcp",
            "not-a-url",
            "ws://localhost/mcp",
        ] {
            let mut http_servers = BTreeMap::new();
            http_servers.insert("bad_http".to_string(), http_server(bad_url));
            assert!(
                validate_mcp_servers(&http_servers).is_err(),
                "expected StreamableHttp url {bad_url:?} to fail validation"
            );

            let mut sse_servers = BTreeMap::new();
            sse_servers.insert("bad_sse".to_string(), sse_server(bad_url));
            assert!(
                validate_mcp_servers(&sse_servers).is_err(),
                "expected Sse url {bad_url:?} to fail validation"
            );
        }
    }

    #[test]
    fn validate_mcp_servers_rejects_invalid_server_names() {
        for bad_name in [
            "",
            "has space",
            "has.dot",
            "has/slash",
            "has:colon",
            "semi;colon",
        ] {
            let mut servers = BTreeMap::new();
            servers.insert(bad_name.to_string(), stdio_server("echo"));
            assert!(
                validate_mcp_servers(&servers).is_err(),
                "expected server name {bad_name:?} to fail validation"
            );
        }
    }

    #[test]
    fn validate_mcp_servers_accepts_valid_names_and_transports() {
        let mut servers = BTreeMap::new();
        servers.insert("Alpha_1-beta".to_string(), stdio_server("npx"));
        servers.insert(
            "http_server-2".to_string(),
            http_server("https://mcp.example.com/mcp"),
        );
        servers.insert(
            "sse_server-3".to_string(),
            sse_server("http://127.0.0.1:9000/sse"),
        );
        validate_mcp_servers(&servers).expect("valid MCP servers should pass validation");
    }

    #[test]
    fn merge_mcp_servers_combines_distinct_and_overrides_matching() {
        let dir = TempDir::new().expect("create temp dir");
        std::fs::write(
            dir.path().join(".mcp.json"),
            r#"{
                "mcpServers": {
                    "shared": {
                        "command": "project-cmd"
                    },
                    "project_only": {
                        "type": "sse",
                        "url": "https://project.example.com/sse"
                    }
                }
            }"#,
        )
        .expect("write .mcp.json");

        let mut global = BTreeMap::new();
        global.insert("global_only".to_string(), stdio_server("global-cmd"));
        global.insert("shared".to_string(), stdio_server("old-global-cmd"));

        let merged = merge_mcp_servers(&global, dir.path());
        assert_eq!(merged.len(), 3);

        match &merged.get("global_only").expect("global_only").transport {
            McpTransportConfig::Stdio { command, .. } => assert_eq!(command, "global-cmd"),
            other => panic!("expected Stdio, got {other:?}"),
        }
        match &merged.get("shared").expect("shared").transport {
            McpTransportConfig::Stdio { command, .. } => assert_eq!(command, "project-cmd"),
            other => panic!("expected Stdio, got {other:?}"),
        }
        match &merged.get("project_only").expect("project_only").transport {
            McpTransportConfig::Sse { url, .. } => {
                assert_eq!(url, "https://project.example.com/sse")
            }
            other => panic!("expected Sse, got {other:?}"),
        }
    }

    #[test]
    fn merge_mcp_servers_preserves_global_when_project_file_missing() {
        let dir = TempDir::new().expect("create temp dir");
        let mut global = BTreeMap::new();
        global.insert("alpha".to_string(), stdio_server("alpha-cmd"));
        global.insert(
            "beta".to_string(),
            http_server("https://beta.example.com/mcp"),
        );

        let merged = merge_mcp_servers(&global, dir.path());
        assert_eq!(merged.len(), 2);
        assert!(merged.contains_key("alpha"));
        assert!(merged.contains_key("beta"));
    }

    #[test]
    fn malformed_mcp_json_falls_back_gracefully_preserving_global_servers() {
        let dir = TempDir::new().expect("create temp dir");
        std::fs::write(dir.path().join(".mcp.json"), "{ not valid json !!!")
            .expect("write malformed .mcp.json");

        assert!(parse_mcp_json("{ not valid json !!!").is_err());

        let loaded = load_project_mcp_servers(dir.path());
        assert!(
            loaded.is_empty(),
            "malformed .mcp.json should return empty map"
        );

        let mut global = BTreeMap::new();
        global.insert("kept".to_string(), stdio_server("kept-cmd"));

        let merged = merge_mcp_servers(&global, dir.path());
        assert_eq!(merged.len(), 1);
        match &merged.get("kept").expect("kept server preserved").transport {
            McpTransportConfig::Stdio { command, .. } => assert_eq!(command, "kept-cmd"),
            other => panic!("expected Stdio, got {other:?}"),
        }
    }
}
