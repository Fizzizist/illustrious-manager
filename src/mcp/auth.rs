use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use async_trait::async_trait;
use rmcp::transport::auth::{
    AuthError, AuthorizationManager, AuthorizationRequest, AuthorizationSession,
    ClientCredentialsConfig, CredentialRefreshGuard, CredentialStore, OAuthClientConfig,
    OAuthTokenResponse, StoredCredentials,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

use crate::mcp::config::McpOAuthConfig;

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredOAuthCredentials {
    pub client_id: String,
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub token_type: String,
    pub expires_at: Option<u64>,
    pub scopes: Vec<String>,
}

impl fmt::Debug for StoredOAuthCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredOAuthCredentials")
            .field("client_id", &self.client_id)
            .field("access_token", &"[REDACTED]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("token_type", &self.token_type)
            .field("expires_at", &self.expires_at)
            .field("scopes", &self.scopes)
            .finish()
    }
}

pub fn default_token_dir() -> PathBuf {
    dirs::config_dir()
        .map(|d| d.join("illustrious-manager").join("mcp-tokens"))
        .unwrap_or_else(|| PathBuf::from("./mcp-tokens"))
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct FileCredentialStore {
    path: PathBuf,
    refresh_guard: Arc<Mutex<()>>,
}

impl FileCredentialStore {
    pub fn new(dir: PathBuf, server_name: &str) -> Self {
        Self {
            path: dir.join(format!("{server_name}.json")),
            refresh_guard: Arc::new(Mutex::new(())),
        }
    }

    pub async fn load(&self) -> anyhow::Result<Option<StoredOAuthCredentials>> {
        let contents = match tokio::fs::read_to_string(&self.path).await {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "Failed to read OAuth credentials at {}",
                        self.path.display()
                    )
                });
            }
        };
        let creds: StoredOAuthCredentials = serde_json::from_str(&contents).with_context(|| {
            format!(
                "Failed to parse OAuth credentials at {}",
                self.path.display()
            )
        })?;
        Ok(Some(creds))
    }

    pub async fn save(&self, creds: &StoredOAuthCredentials) -> anyhow::Result<()> {
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        tokio::fs::create_dir_all(parent).await.with_context(|| {
            format!(
                "Failed to create OAuth credential directory {}",
                parent.display()
            )
        })?;
        let json =
            serde_json::to_string_pretty(creds).context("Failed to serialize OAuth credentials")?;

        let file_name = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("credentials.json");
        let tmp_path = parent.join(format!(".{file_name}.{}.tmp", uuid::Uuid::now_v7()));

        let mut opts = tokio::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        opts.mode(0o600);

        let mut file = opts.open(&tmp_path).await.with_context(|| {
            format!(
                "Failed to create temporary OAuth credentials file at {}",
                tmp_path.display()
            )
        })?;

        let write_result = async {
            file.write_all(json.as_bytes()).await?;
            file.flush().await?;
            file.sync_all().await?;
            Ok::<(), std::io::Error>(())
        }
        .await;
        drop(file);

        if let Err(e) = write_result {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(e).with_context(|| {
                format!(
                    "Failed to write temporary OAuth credentials at {}",
                    tmp_path.display()
                )
            });
        }

        if let Err(e) = tokio::fs::rename(&tmp_path, &self.path).await {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(e).with_context(|| {
                format!(
                    "Failed to replace OAuth credentials at {}",
                    self.path.display()
                )
            });
        }
        Ok(())
    }

    pub async fn clear(&self) -> anyhow::Result<()> {
        match tokio::fs::remove_file(&self.path).await {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e).with_context(|| {
                format!(
                    "Failed to remove OAuth credentials at {}",
                    self.path.display()
                )
            }),
        }
    }
}

#[derive(Deserialize)]
struct TokenResponseFields {
    access_token: String,
    token_type: String,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    scope: Option<String>,
}

#[async_trait]
impl CredentialStore for FileCredentialStore {
    async fn acquire_refresh_guard(&self) -> Result<Option<CredentialRefreshGuard>, AuthError> {
        let guard = Arc::clone(&self.refresh_guard).lock_owned().await;
        Ok(Some(CredentialRefreshGuard::new(guard)))
    }

    async fn load(&self) -> Result<Option<StoredCredentials>, AuthError> {
        let Some(creds) = self
            .load()
            .await
            .map_err(|e| AuthError::CredentialStoreError(e.to_string()))?
        else {
            return Ok(None);
        };

        let mut token_json = serde_json::Map::new();
        token_json.insert(
            "access_token".to_string(),
            serde_json::Value::String(creds.access_token),
        );
        let token_type = if creds.token_type.is_empty() {
            "Bearer".to_string()
        } else {
            creds.token_type
        };
        token_json.insert(
            "token_type".to_string(),
            serde_json::Value::String(token_type),
        );
        if let Some(refresh) = creds.refresh_token {
            token_json.insert(
                "refresh_token".to_string(),
                serde_json::Value::String(refresh),
            );
        }
        if !creds.scopes.is_empty() {
            token_json.insert(
                "scope".to_string(),
                serde_json::Value::String(creds.scopes.join(" ")),
            );
        }

        // Leave expires_in and token_received_at as None when expires_at is absent
        // so rmcp uses the token and reactively refreshes on 401.
        let token_received_at = if let Some(ts) = creds.expires_at {
            let now = now_epoch_secs();
            let remaining = ts.saturating_sub(now);
            token_json.insert(
                "expires_in".to_string(),
                serde_json::Value::Number(serde_json::Number::from(remaining)),
            );
            Some(now)
        } else {
            None
        };

        let token_response: OAuthTokenResponse =
            serde_json::from_value(serde_json::Value::Object(token_json))
                .map_err(|e| AuthError::CredentialStoreError(e.to_string()))?;

        Ok(Some(StoredCredentials::new(
            creds.client_id,
            Some(token_response),
            creds.scopes,
            token_received_at,
        )))
    }

    async fn save(&self, credentials: StoredCredentials) -> Result<(), AuthError> {
        let Some(token_response) = credentials.token_response else {
            return self
                .clear()
                .await
                .map_err(|e| AuthError::CredentialStoreError(e.to_string()));
        };

        let val = serde_json::to_value(&token_response)
            .map_err(|e| AuthError::CredentialStoreError(e.to_string()))?;
        let fields: TokenResponseFields = serde_json::from_value(val)
            .map_err(|e| AuthError::CredentialStoreError(e.to_string()))?;

        let expires_at = fields.expires_in.map(|secs| {
            credentials
                .token_received_at
                .unwrap_or_else(now_epoch_secs)
                .saturating_add(secs)
        });
        let scopes = if !credentials.granted_scopes.is_empty() {
            credentials.granted_scopes
        } else if let Some(scope_str) = fields.scope {
            scope_str.split_whitespace().map(str::to_string).collect()
        } else {
            Vec::new()
        };
        let token_type = if fields.token_type.eq_ignore_ascii_case("bearer") {
            "Bearer".to_string()
        } else {
            fields.token_type
        };

        let stored = StoredOAuthCredentials {
            client_id: credentials.client_id,
            access_token: fields.access_token,
            refresh_token: fields.refresh_token,
            token_type,
            expires_at,
            scopes,
        };
        self.save(&stored)
            .await
            .map_err(|e| AuthError::CredentialStoreError(e.to_string()))
    }

    async fn clear(&self) -> Result<(), AuthError> {
        self.clear()
            .await
            .map_err(|e| AuthError::CredentialStoreError(e.to_string()))
    }
}

pub async fn new_auth_manager(
    server_name: &str,
    url: &str,
    token_dir: PathBuf,
) -> anyhow::Result<AuthorizationManager> {
    let mut manager = AuthorizationManager::new_allowing_private_addresses(url)
        .await
        .with_context(|| {
            format!("Failed to initialize OAuth manager for MCP server '{server_name}'")
        })?;
    manager.set_credential_store(FileCredentialStore::new(token_dir, server_name));
    Ok(manager)
}

pub async fn build_auth_manager(
    server_name: &str,
    url: &str,
    oauth: &McpOAuthConfig,
    token_dir: PathBuf,
) -> anyhow::Result<AuthorizationManager> {
    let mut manager = new_auth_manager(server_name, url, token_dir).await?;

    let has_stored = manager.initialize_from_store().await.with_context(|| {
        format!("Failed to load stored OAuth credentials for MCP server '{server_name}'")
    })?;

    if oauth.grant_type.as_deref() == Some("client_credentials") {
        let client_id = oauth.client_id.clone().with_context(|| {
            format!("MCP server '{server_name}' client_credentials OAuth requires client_id")
        })?;
        let client_secret = oauth.client_secret.clone().with_context(|| {
            format!("MCP server '{server_name}' client_credentials OAuth requires client_secret")
        })?;

        if !has_stored {
            let resolution = manager.resolve_metadata().await.with_context(|| {
                format!("Failed to resolve OAuth metadata for MCP server '{server_name}'")
            })?;
            manager.set_metadata(resolution.metadata);
        }

        let cc_config = ClientCredentialsConfig::ClientSecret {
            client_id,
            client_secret,
            scopes: oauth.scopes.clone(),
            resource: Some(url.to_string()),
        };
        manager
            .configure_client_credentials(&cc_config)
            .with_context(|| {
                format!("Failed to configure client_credentials for MCP server '{server_name}'")
            })?;

        let needs_exchange = !has_stored
            || matches!(
                manager.get_access_token().await,
                Err(AuthError::AuthorizationRequired)
            );
        if needs_exchange {
            manager
                .exchange_client_credentials(&cc_config)
                .await
                .with_context(|| {
                    format!("Failed to exchange client_credentials for MCP server '{server_name}'")
                })?;
        }
        return Ok(manager);
    }

    if has_stored && let Some(client_id) = &oauth.client_id {
        let mut client_cfg =
            OAuthClientConfig::new(client_id, url).with_scopes(oauth.scopes.clone());
        if let Some(client_secret) = &oauth.client_secret {
            client_cfg = client_cfg.with_client_secret(client_secret);
        }
        manager.configure_client(client_cfg).with_context(|| {
            format!("Failed to configure OAuth client for MCP server '{server_name}'")
        })?;
    }

    Ok(manager)
}

pub async fn run_pkce_auth_flow(
    server_name: &str,
    mut auth_manager: AuthorizationManager,
    oauth: &McpOAuthConfig,
    www_authenticate: Option<&str>,
    timeout: Duration,
) -> anyhow::Result<AuthorizationManager> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("Failed to bind localhost OAuth callback listener")?;
    let port = listener
        .local_addr()
        .context("Failed to read OAuth callback listener address")?
        .port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");

    let resolution = auth_manager
        .resolve_metadata_from_challenge(www_authenticate)
        .await
        .context("Failed to resolve OAuth metadata for PKCE flow")?;
    auth_manager.set_metadata(resolution.metadata);

    let mut req = AuthorizationRequest::new(&redirect_uri).with_client_name("illustrious-manager");
    if let Some(challenge) = www_authenticate {
        req = req.with_challenge(challenge);
    }
    if !oauth.scopes.is_empty() {
        req = req.with_scopes(oauth.scopes.clone());
    } else {
        req = req.with_initial_scope_selection();
    }
    if let Some(client_id) = &oauth.client_id {
        req = req.with_preregistered_client(client_id);
    }
    if let Some(client_secret) = &oauth.client_secret {
        req = req.with_client_secret(client_secret);
    }

    let session = AuthorizationSession::new(auth_manager, req)
        .await
        .map_err(|(_, e)| anyhow::anyhow!("Failed to start OAuth authorization session: {e}"))?;

    let auth_url = session.get_authorization_url();
    crate::logging::log_info(&format!(
        "MCP OAuth authorization required for '{server_name}'. Open URL in browser: {auth_url}"
    ));
    // Interactive OAuth browser authorization runs before TUI raw mode starts;
    // write directly to stderr so users see the authorization URL without --debug.
    {
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr(),
            "MCP server '{server_name}' requires OAuth authorization. Open this URL in your browser:\n  {auth_url}"
        );
        let _ = std::io::stderr().flush();
    }

    let callback_url = tokio::time::timeout(timeout, async {
        loop {
            let (stream, _) = listener
                .accept()
                .await
                .context("Failed to accept OAuth callback connection")?;
            let (read_half, mut write_half) = stream.into_split();
            let mut reader = BufReader::new(read_half);
            let mut request_line = String::new();
            if reader.read_line(&mut request_line).await.unwrap_or(0) == 0 {
                continue;
            }
            let target = request_line
                .split_whitespace()
                .nth(1)
                .unwrap_or("/")
                .to_string();

            if !target.starts_with("/callback") {
                let body = b"Not Found";
                let resp = format!(
                    "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = write_half.write_all(resp.as_bytes()).await;
                let _ = write_half.write_all(body).await;
                let _ = write_half.flush().await;
                continue;
            }

            let body = b"<html><body>Authorization complete. You may close this window.</body></html>";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = write_half.write_all(resp.as_bytes()).await;
            let _ = write_half.write_all(body).await;
            let _ = write_half.flush().await;

            return Ok::<String, anyhow::Error>(format!("http://127.0.0.1:{port}{target}"));
        }
    })
    .await
    .context("Timed out waiting for OAuth callback")??;

    session
        .handle_callback_url(&callback_url)
        .await
        .context("Failed to exchange OAuth authorization code")?;

    Ok(session.auth_manager)
}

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
                                        "resultType": "complete",
                                        "supportedVersions": ["2026-07-28"],
                                        "capabilities": {"tools": {}},
                                        "ttlMs": 0,
                                        "cacheScope": "private",
                                        "_meta": {
                                            "io.modelcontextprotocol/serverInfo": {
                                                "name": "oauth_srv",
                                                "version": "1.0"
                                            }
                                        }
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

    fn request_has_client_secret(
        req: &HttpRequest,
        expected_id: &str,
        expected_secret: &str,
    ) -> bool {
        let body_str = String::from_utf8_lossy(&req.body);
        let form_ok = body_str
            .split('&')
            .any(|p| p == format!("client_id={expected_id}"))
            && body_str
                .split('&')
                .any(|p| p == format!("client_secret={expected_secret}"));
        if form_ok {
            return true;
        }
        if let Some(auth) = req.headers.get("authorization")
            && let Some(encoded) = auth.strip_prefix("Basic ")
        {
            use base64::Engine;
            if let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(encoded)
                && let Ok(pair) = String::from_utf8(decoded)
            {
                return pair == format!("{expected_id}:{expected_secret}");
            }
        }
        false
    }

    #[tokio::test]
    async fn file_credential_store_save_replaces_file_atomically_with_private_permissions() {
        let dir = tempfile::TempDir::new().expect("create temp dir");
        let store = FileCredentialStore::new(dir.path().to_path_buf(), "atomic_srv");

        let creds1 = StoredOAuthCredentials {
            client_id: "client-1".to_string(),
            access_token: "token-1".to_string(),
            refresh_token: Some("refresh-1".to_string()),
            token_type: "Bearer".to_string(),
            expires_at: Some(1_800_000_000),
            scopes: vec!["mcp:read".to_string()],
        };
        store.save(&creds1).await.expect("save creds1");

        let path = dir.path().join("atomic_srv.json");
        let mut reader = std::fs::File::open(&path).expect("open saved credentials");

        let creds2 = StoredOAuthCredentials {
            client_id: "client-2".to_string(),
            access_token: "token-2".to_string(),
            refresh_token: Some("refresh-2".to_string()),
            token_type: "Bearer".to_string(),
            expires_at: Some(1_900_000_000),
            scopes: vec!["mcp:write".to_string()],
        };
        store.save(&creds2).await.expect("overwrite with creds2");

        let mut snapshot = String::new();
        std::io::Read::read_to_string(&mut reader, &mut snapshot)
            .expect("read pre-overwrite open handle");
        let parsed_snapshot: StoredOAuthCredentials = serde_json::from_str(&snapshot)
            .expect("pre-overwrite open handle must still contain valid JSON");
        assert_eq!(
            parsed_snapshot, creds1,
            "save must atomically replace the credential file instead of truncating in place"
        );

        let loaded = store
            .load()
            .await
            .expect("load creds2")
            .expect("creds2 should exist");
        assert_eq!(loaded, creds2);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path)
                .expect("stat credential file")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(
                mode, 0o600,
                "credential file must have 0o600 permissions, got {mode:o}"
            );
        }
    }

    #[tokio::test]
    async fn client_credentials_renews_expired_cached_token_on_reconnect() {
        let token_dir = tempfile::TempDir::new().expect("create token dir");
        let seed_store = FileCredentialStore::new(token_dir.path().to_path_buf(), "cc_srv");
        seed_store
            .save(&StoredOAuthCredentials {
                client_id: "cc-client".to_string(),
                access_token: "stale-cc-token".to_string(),
                refresh_token: None,
                token_type: "Bearer".to_string(),
                expires_at: Some(1),
                scopes: vec!["mcp:tools".to_string()],
            })
            .await
            .expect("seed expired client_credentials token");

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind tcp listener");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");

        let token_requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let token_requests_clone = Arc::clone(&token_requests);
        let base_url_clone = base_url.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let token_reqs = Arc::clone(&token_requests_clone);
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
                                "grant_types_supported": ["client_credentials"],
                                "token_endpoint_auth_methods_supported": ["client_secret_post", "client_secret_basic"],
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
                            let body_str = String::from_utf8_lossy(&req.body).into_owned();
                            token_reqs.lock().await.push(body_str.clone());

                            if !body_str.contains("grant_type=client_credentials")
                                || !request_has_client_secret(&req, "cc-client", "cc-secret")
                            {
                                let err_body = serde_json::to_vec(&serde_json::json!({
                                    "error": "invalid_client",
                                }))
                                .expect("serialize error");
                                let _ = write_http_response(
                                    &mut write_half,
                                    "401 Unauthorized",
                                    &[("Content-Type", "application/json")],
                                    &err_body,
                                )
                                .await;
                                continue;
                            }

                            let body = serde_json::to_vec(&serde_json::json!({
                                "access_token": "renewed-cc-token",
                                "token_type": "Bearer",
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
                            if auth != Some("Bearer renewed-cc-token") {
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
                                        "resultType": "complete",
                                        "supportedVersions": ["2026-07-28"],
                                        "capabilities": {"tools": {}},
                                        "ttlMs": 0,
                                        "cacheScope": "private",
                                        "_meta": {
                                            "io.modelcontextprotocol/serverInfo": {
                                                "name": "cc_srv",
                                                "version": "1.0"
                                            }
                                        }
                                    }
                                }),
                                "tools/list" => serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "ping",
                                            "description": "CC ping",
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {}
                                            }
                                        }]
                                    }
                                }),
                                "tools/call" => serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "content": [{"type": "text", "text": "cc-pong"}],
                                        "isError": false
                                    }
                                }),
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
            "cc_srv".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::StreamableHttp {
                    url: format!("{base_url}/mcp"),
                    headers: Default::default(),
                },
                timeout_secs: Some(5),
                oauth: Some(McpOAuthConfig {
                    client_id: Some("cc-client".to_string()),
                    client_secret: Some("cc-secret".to_string()),
                    scopes: vec!["mcp:tools".to_string()],
                    grant_type: Some("client_credentials".to_string()),
                }),
            },
        );

        let manager =
            McpManager::connect_all_with_token_dir(&servers, token_dir.path().to_path_buf()).await;
        assert_eq!(
            manager.connected_servers(),
            vec!["cc_srv"],
            "expired cached client_credentials token must be renewed automatically"
        );

        let tools = manager.tools();
        let ping = tools
            .iter()
            .find(|t| t.name() == "mcp__cc_srv__ping")
            .expect("cc ping tool should be registered");
        let res = ping
            .execute(serde_json::json!({}))
            .await
            .expect("cc ping should succeed");
        assert!(!res.is_error);
        assert_eq!(res.content, vec![ContentBlock::Text("cc-pong".to_string())]);

        let updated = FileCredentialStore::new(token_dir.path().to_path_buf(), "cc_srv")
            .load()
            .await
            .expect("load renewed credentials")
            .expect("renewed credentials should be persisted");
        assert_eq!(updated.access_token, "renewed-cc-token");

        let reqs = token_requests.lock().await;
        assert!(
            reqs.iter()
                .any(|body| body.contains("grant_type=client_credentials")),
            "expected client_credentials exchange request, got: {reqs:?}"
        );

        manager.shutdown().await;
        server_task.abort();
    }

    #[tokio::test]
    async fn oauth_401_refresh_preserves_client_secret_on_cached_token_reload() {
        let token_dir = tempfile::TempDir::new().expect("create token dir");
        let seed_store = FileCredentialStore::new(token_dir.path().to_path_buf(), "conf_srv");
        seed_store
            .save(&StoredOAuthCredentials {
                client_id: "confidential-client".to_string(),
                access_token: "expired-token".to_string(),
                refresh_token: Some("valid-refresh".to_string()),
                token_type: "Bearer".to_string(),
                expires_at: None,
                scopes: vec!["mcp:tools".to_string()],
            })
            .await
            .expect("seed initial confidential credentials");

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind tcp listener");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");
        let base_url_clone = base_url.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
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
                                "token_endpoint_auth_methods_supported": ["client_secret_post", "client_secret_basic"],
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
                            if !body_str.contains("refresh_token=valid-refresh")
                                || !request_has_client_secret(
                                    &req,
                                    "confidential-client",
                                    "super-secret",
                                )
                            {
                                let err_body = serde_json::to_vec(&serde_json::json!({
                                    "error": "invalid_client",
                                    "error_description": "client_secret required for refresh",
                                }))
                                .expect("serialize error");
                                let _ = write_http_response(
                                    &mut write_half,
                                    "401 Unauthorized",
                                    &[("Content-Type", "application/json")],
                                    &err_body,
                                )
                                .await;
                                continue;
                            }

                            let body = serde_json::to_vec(&serde_json::json!({
                                "access_token": "fresh-confidential-token",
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
                            if auth != Some("Bearer fresh-confidential-token") {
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
                                        "resultType": "complete",
                                        "supportedVersions": ["2026-07-28"],
                                        "capabilities": {"tools": {}},
                                        "ttlMs": 0,
                                        "cacheScope": "private",
                                        "_meta": {
                                            "io.modelcontextprotocol/serverInfo": {
                                                "name": "conf_srv",
                                                "version": "1.0"
                                            }
                                        }
                                    }
                                }),
                                "tools/list" => serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "ping",
                                            "description": "Confidential ping",
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {}
                                            }
                                        }]
                                    }
                                }),
                                "tools/call" => serde_json::json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "content": [{"type": "text", "text": "conf-pong"}],
                                        "isError": false
                                    }
                                }),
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
            "conf_srv".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::StreamableHttp {
                    url: format!("{base_url}/mcp"),
                    headers: Default::default(),
                },
                timeout_secs: Some(5),
                oauth: Some(McpOAuthConfig {
                    client_id: Some("confidential-client".to_string()),
                    client_secret: Some("super-secret".to_string()),
                    scopes: vec!["mcp:tools".to_string()],
                    grant_type: None,
                }),
            },
        );

        let manager =
            McpManager::connect_all_with_token_dir(&servers, token_dir.path().to_path_buf()).await;
        assert_eq!(
            manager.connected_servers(),
            vec!["conf_srv"],
            "confidential client refresh must preserve client_secret when reloading cached tokens"
        );

        let tools = manager.tools();
        let ping = tools
            .iter()
            .find(|t| t.name() == "mcp__conf_srv__ping")
            .expect("confidential ping tool should be registered");
        let res = ping
            .execute(serde_json::json!({}))
            .await
            .expect("confidential ping should succeed");
        assert!(!res.is_error);
        assert_eq!(
            res.content,
            vec![ContentBlock::Text("conf-pong".to_string())]
        );

        let updated = FileCredentialStore::new(token_dir.path().to_path_buf(), "conf_srv")
            .load()
            .await
            .expect("load refreshed credentials")
            .expect("refreshed credentials should be persisted");
        assert_eq!(updated.access_token, "fresh-confidential-token");

        manager.shutdown().await;
        server_task.abort();
    }
}
