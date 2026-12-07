use std::io::Write;

use tempfile::{NamedTempFile, TempDir};

#[test]
fn test_parse_valid_config() {
    let toml_content = r#"
[vertex]
project = "my-project"
region = "us-east5"
model = "claude-sonnet-4-20250514"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert_eq!(config.vertex.project, "my-project");
    assert_eq!(config.vertex.region, "us-east5");
    assert_eq!(config.vertex.model, "claude-sonnet-4-20250514");
}

#[test]
fn test_parse_config_with_defaults() {
    let toml_content = r#"
[vertex]
project = "my-project"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert_eq!(config.vertex.project, "my-project");
    assert_eq!(config.vertex.region, "us-east5");
    assert_eq!(config.vertex.model, "claude-sonnet-4-20250514");
}

#[test]
fn test_cli_overrides_config() {
    let toml_content = r#"
[vertex]
project = "file-project"
region = "us-east5"
model = "claude-sonnet-4-20250514"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let mut config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    illustrious_manager::config::apply_overrides(
        &mut config,
        Some("cli-project"),
        Some("europe-west1"),
        Some("claude-opus-4-20250514"),
    );

    assert_eq!(config.vertex.project, "cli-project");
    assert_eq!(config.vertex.region, "europe-west1");
    assert_eq!(config.vertex.model, "claude-opus-4-20250514");
}

#[test]
fn test_partial_cli_overrides() {
    let toml_content = r#"
[vertex]
project = "file-project"
region = "us-central1"
model = "claude-haiku-4-20250514"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let mut config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    illustrious_manager::config::apply_overrides(&mut config, Some("cli-project"), None, None);

    assert_eq!(config.vertex.project, "cli-project");
    assert_eq!(config.vertex.region, "us-central1");
    assert_eq!(config.vertex.model, "claude-haiku-4-20250514");
}

#[test]
fn test_validate_empty_project() {
    let toml_content = r#"
[vertex]
project = ""
region = "us-east5"
model = "claude-sonnet-4-20250514"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    let result = illustrious_manager::config::validate(&config, Some(tmp.path()));
    assert!(result.is_err());
    let err_msg = result.expect_err("Expected validation to fail").to_string();
    assert!(
        err_msg.contains("project"),
        "Error should mention 'project'"
    );
}

#[test]
fn test_validate_shows_correct_path_for_custom_config() {
    let toml_content = r#"
[vertex]
project = ""
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    let result = illustrious_manager::config::validate(&config, Some(tmp.path()));

    assert!(result.is_err());
    let err_msg = result.expect_err("Expected validation to fail").to_string();
    assert!(
        err_msg.contains(&tmp.path().display().to_string()),
        "Error should mention the actual config path that was used"
    );
}

#[test]
fn test_load_config_auto_creates_file() {
    let temp_dir = TempDir::new().expect("Failed to create temp directory");
    let config_path = temp_dir.path().join("new_config.toml");

    assert!(!config_path.exists());

    let config = illustrious_manager::config::load_config(Some(&config_path))
        .expect("Failed to auto-create and load config");

    assert!(config_path.exists());

    assert_eq!(config.vertex.project, "");
    assert_eq!(config.vertex.region, "us-east5");
    assert_eq!(config.vertex.model, "claude-sonnet-4-20250514");

    let file_content =
        std::fs::read_to_string(&config_path).expect("Failed to read created config file");
    assert!(file_content.contains("[vertex]"));
    assert!(file_content.contains("project = \"\""));
    assert!(file_content.contains("region = \"us-east5\""));
    assert!(file_content.contains("model = \"claude-sonnet-4-20250514\""));
    assert!(file_content.contains("# Required: your GCP project ID"));
}

#[test]
fn test_parse_zai_config() {
    let toml_content = r#"
backend = "zai"

[vertex]
project = "my-project"
region = "us-east5"
model = "claude-sonnet-4-20250514"

[zai]
api_key = "test-api-key"
model = "glm-5.1"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert_eq!(config.backend, "zai");
    let zai = config.zai.as_ref().expect("zai config should be present");
    assert_eq!(zai.api_key, "test-api-key");
    assert_eq!(zai.model, "glm-5.1");
}

#[test]
fn test_backend_defaults_to_vertex() {
    let toml_content = r#"
[vertex]
project = "my-project"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert_eq!(config.backend, "vertex");
}

#[test]
fn test_zai_config_uses_default_model() {
    let toml_content = r#"
backend = "zai"

[vertex]
project = "my-project"

[zai]
api_key = "test-api-key"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    let zai = config.zai.as_ref().expect("zai config should be present");
    assert_eq!(zai.model, "glm-5.1");
}

#[test]
fn test_cli_model_overrides_zai_model() {
    let toml_content = r#"
backend = "zai"

[vertex]
project = "my-project"

[zai]
api_key = "test-api-key"
model = "glm-5.1"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let mut config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    illustrious_manager::config::apply_overrides(&mut config, None, None, Some("glm-4"));

    let zai = config.zai.as_ref().expect("zai config should be present");
    assert_eq!(zai.model, "glm-4");
}

#[test]
fn test_cli_vertex_flags_ignored_for_zai_backend() {
    let toml_content = r#"
backend = "zai"

[vertex]
project = "original-project"
region = "us-east5"

[zai]
api_key = "test-api-key"
model = "glm-5.1"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let mut config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    illustrious_manager::config::apply_overrides(
        &mut config,
        Some("cli-project"),
        Some("europe-west1"),
        None,
    );

    assert_eq!(
        config.vertex.project, "original-project",
        "project flag should not affect vertex config when backend is zai"
    );
}

#[test]
fn test_parse_anthropic_config_with_defaults() {
    let toml_content = r#"
backend = "anthropic"

[vertex]
project = "my-project"

[anthropic]
api_key = "test-api-key"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert_eq!(config.backend, "anthropic");
    let a = config
        .anthropic
        .as_ref()
        .expect("anthropic config should be present");
    assert_eq!(a.api_key, "test-api-key");
    assert_eq!(a.base_url, "https://api.anthropic.com/v1");
    assert_eq!(a.model, "claude-opus-4-8");
}

#[test]
fn test_cli_model_overrides_anthropic_model() {
    let toml_content = r#"
backend = "anthropic"

[vertex]
project = "my-project"

[anthropic]
api_key = "test-api-key"
model = "claude-opus-4-8"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let mut config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    illustrious_manager::config::apply_overrides(
        &mut config,
        None,
        None,
        Some("claude-sonnet-4-20250514"),
    );

    let a = config
        .anthropic
        .as_ref()
        .expect("anthropic config should be present");
    assert_eq!(a.model, "claude-sonnet-4-20250514");
}

#[test]
fn test_cli_vertex_flags_ignored_for_anthropic_backend() {
    let toml_content = r#"
backend = "anthropic"

[vertex]
project = "original-project"
region = "us-east5"

[anthropic]
api_key = "test-api-key"
model = "claude-opus-4-8"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let mut config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    illustrious_manager::config::apply_overrides(
        &mut config,
        Some("cli-project"),
        Some("europe-west1"),
        None,
    );

    assert_eq!(
        config.vertex.project, "original-project",
        "project flag should not affect vertex config when backend is anthropic"
    );
}

#[test]
fn test_omitted_mcp_servers_defaults_to_empty() {
    let toml_content = r#"
[vertex]
project = "my-project"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert!(config.mcp_servers.is_empty());
}

#[test]
fn test_parse_mcp_servers_toml_all_transports() {
    use illustrious_manager::mcp::config::McpTransportConfig;

    let toml_content = r#"
[vertex]
project = "my-project"

[mcp_servers.stdio_minimal]
type = "stdio"
command = "mcp-minimal"

[mcp_servers.stdio_full]
type = "stdio"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
timeout_secs = 45

[mcp_servers.stdio_full.env]
API_TOKEN = "stdio-env-secret"

[mcp_servers.http_minimal]
type = "streamable_http"
url = "https://minimal.example.com/mcp"

[mcp_servers.http_full]
type = "streamable_http"
url = "https://full.example.com/mcp"
timeout_secs = 90

[mcp_servers.http_full.headers]
Authorization = "Bearer http-header-secret"

[mcp_servers.http_full.oauth]
client_id = "my-client"
client_secret = "oauth-client-secret"
scopes = ["read", "write"]
grant_type = "client_credentials"

[mcp_servers.sse_server]
type = "sse"
url = "http://localhost:8080/sse"

[mcp_servers.sse_server.headers]
X-Api-Key = "sse-header-secret"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");
    assert_eq!(config.mcp_servers.len(), 5);

    let stdio_min = config
        .mcp_servers
        .get("stdio_minimal")
        .expect("stdio_minimal present");
    assert_eq!(stdio_min.timeout_secs, None);
    assert!(stdio_min.oauth.is_none());
    match &stdio_min.transport {
        McpTransportConfig::Stdio { command, args, env } => {
            assert_eq!(command, "mcp-minimal");
            assert!(args.is_empty());
            assert!(env.is_empty());
        }
        other => panic!("expected Stdio transport, got {other:?}"),
    }

    let stdio_full = config
        .mcp_servers
        .get("stdio_full")
        .expect("stdio_full present");
    assert_eq!(stdio_full.timeout_secs, Some(45));
    match &stdio_full.transport {
        McpTransportConfig::Stdio { command, args, env } => {
            assert_eq!(command, "npx");
            assert_eq!(
                args,
                &vec!["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
            );
            assert_eq!(
                env.get("API_TOKEN").map(String::as_str),
                Some("stdio-env-secret")
            );
        }
        other => panic!("expected Stdio transport, got {other:?}"),
    }

    let http_min = config
        .mcp_servers
        .get("http_minimal")
        .expect("http_minimal present");
    assert_eq!(http_min.timeout_secs, None);
    assert!(http_min.oauth.is_none());
    match &http_min.transport {
        McpTransportConfig::StreamableHttp { url, headers } => {
            assert_eq!(url, "https://minimal.example.com/mcp");
            assert!(headers.is_empty());
        }
        other => panic!("expected StreamableHttp transport, got {other:?}"),
    }

    let http_full = config
        .mcp_servers
        .get("http_full")
        .expect("http_full present");
    assert_eq!(http_full.timeout_secs, Some(90));
    match &http_full.transport {
        McpTransportConfig::StreamableHttp { url, headers } => {
            assert_eq!(url, "https://full.example.com/mcp");
            assert_eq!(
                headers.get("Authorization").map(String::as_str),
                Some("Bearer http-header-secret")
            );
        }
        other => panic!("expected StreamableHttp transport, got {other:?}"),
    }
    let oauth = http_full.oauth.as_ref().expect("oauth present");
    assert_eq!(oauth.client_id.as_deref(), Some("my-client"));
    assert_eq!(oauth.client_secret.as_deref(), Some("oauth-client-secret"));
    assert_eq!(oauth.scopes, vec!["read", "write"]);
    assert_eq!(oauth.grant_type.as_deref(), Some("client_credentials"));

    let sse = config
        .mcp_servers
        .get("sse_server")
        .expect("sse_server present");
    match &sse.transport {
        McpTransportConfig::Sse { url, headers } => {
            assert_eq!(url, "http://localhost:8080/sse");
            assert_eq!(
                headers.get("X-Api-Key").map(String::as_str),
                Some("sse-header-secret")
            );
        }
        other => panic!("expected Sse transport, got {other:?}"),
    }
}

#[test]
fn test_config_validate_rejects_invalid_mcp_servers_and_accepts_valid() {
    let invalid_cases = [
        r#"
[vertex]
project = "my-project"
[mcp_servers.empty_cmd]
type = "stdio"
command = "   "
"#,
        r#"
[vertex]
project = "my-project"
[mcp_servers.bad_http_url]
type = "streamable_http"
url = "ftp://example.com/mcp"
"#,
        r#"
[vertex]
project = "my-project"
[mcp_servers.bad_sse_url]
type = "sse"
url = "not-a-url"
"#,
        r#"
[vertex]
project = "my-project"
[mcp_servers."bad.name"]
type = "stdio"
command = "echo"
"#,
        r#"
[vertex]
project = "my-project"
[mcp_servers."bad/name"]
type = "stdio"
command = "echo"
"#,
        r#"
[vertex]
project = "my-project"
[mcp_servers.""]
type = "stdio"
command = "echo"
"#,
    ];

    for toml_content in invalid_cases {
        let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
        write!(tmp, "{}", toml_content).expect("Failed to write to temp file");
        let config = illustrious_manager::config::load_config_from_path(tmp.path())
            .expect("TOML should parse before validation");
        let result = illustrious_manager::config::validate(&config, Some(tmp.path()));
        assert!(
            result.is_err(),
            "Expected config::validate to reject invalid MCP config:\n{toml_content}"
        );
    }

    let valid_toml = r#"
[vertex]
project = "my-project"

[mcp_servers.Valid_Server-01]
type = "stdio"
command = "npx"

[mcp_servers.Remote_HTTP-02]
type = "streamable_http"
url = "https://mcp.example.com/mcp"
"#;
    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", valid_toml).expect("Failed to write to temp file");
    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load valid config");
    illustrious_manager::config::validate(&config, Some(tmp.path()))
        .expect("Valid MCP server names and transports should validate");
}

#[test]
fn test_mcp_secrets_redacted_in_config_message_and_debug() {
    let env_secret = "SUPER_SECRET_ENV_VALUE_9911";
    let http_header_secret = "SUPER_SECRET_HTTP_HEADER_8822";
    let sse_header_secret = "SUPER_SECRET_SSE_HEADER_7733";
    let oauth_secret = "SUPER_SECRET_OAUTH_CLIENT_6644";

    let toml_content = format!(
        r#"
[vertex]
project = "my-project"

[mcp_servers.alpha_stdio]
type = "stdio"
command = "mcp-alpha-cmd"

[mcp_servers.alpha_stdio.env]
MY_SECRET_ENV = "{env_secret}"

[mcp_servers.beta_http]
type = "streamable_http"
url = "https://mcp.beta.example.com/endpoint"

[mcp_servers.beta_http.headers]
Authorization = "{http_header_secret}"

[mcp_servers.beta_http.oauth]
client_id = "public-client-id"
client_secret = "{oauth_secret}"

[mcp_servers.gamma_sse]
type = "sse"
url = "https://mcp.gamma.example.com/sse"

[mcp_servers.gamma_sse.headers]
X-Api-Key = "{sse_header_secret}"
"#
    );

    let mut tmp = NamedTempFile::new().expect("Failed to create temp file");
    write!(tmp, "{}", toml_content).expect("Failed to write to temp file");

    let config = illustrious_manager::config::load_config_from_path(tmp.path())
        .expect("Failed to load config from temp file");

    let config_msg = illustrious_manager::config::generate_config_message(&config);
    let debug_compact = format!("{config:?}");
    let debug_pretty = format!("{config:#?}");

    for output in [&config_msg, &debug_compact, &debug_pretty] {
        for secret in [
            env_secret,
            http_header_secret,
            sse_header_secret,
            oauth_secret,
        ] {
            assert!(
                !output.contains(secret),
                "Secret {secret} leaked in output:\n{output}"
            );
        }

        for non_secret in [
            "alpha_stdio",
            "mcp-alpha-cmd",
            "beta_http",
            "https://mcp.beta.example.com/endpoint",
            "gamma_sse",
            "https://mcp.gamma.example.com/sse",
        ] {
            assert!(
                output.contains(non_secret),
                "Expected non-secret metadata '{non_secret}' in output:\n{output}"
            );
        }
    }
}
