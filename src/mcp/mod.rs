pub mod auth;
pub mod config;

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use async_trait::async_trait;
use futures::StreamExt;
use rmcp::model::{
    CallToolRequestParams, ClientCapabilities, ClientConfig, ContentBlock as RmcpContentBlock,
    Implementation, ProtocolVersion, ResourceContents, ServerJsonRpcMessage,
};
use rmcp::service::{
    ClientLifecycleMode, ClientServiceExt, Peer, RoleClient, RunningService, RxJsonRpcMessage,
    TxJsonRpcMessage,
};
use rmcp::transport::auth::{AuthClient, AuthError, AuthorizationManager};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
};
use rmcp::transport::{TokioChildProcess, Transport};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex, mpsc};
use tokio::task::JoinHandle;

use crate::mcp::config::{DEFAULT_MCP_TIMEOUT_SECS, McpServerConfig, McpTransportConfig};
use crate::tools::Tool;

#[derive(Debug, Clone, PartialEq)]
pub struct McpToolSpec {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpContent {
    Text(String),
    Image {
        media_type: String,
        data: String,
    },
    Resource {
        uri: String,
        text: Option<String>,
        mime_type: Option<String>,
    },
    Audio {
        mime_type: String,
    },
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpCallResult {
    pub content: Vec<McpContent>,
    pub is_error: bool,
}

#[async_trait]
pub trait McpConnection: Send + Sync {
    fn server_name(&self) -> &str;
    async fn list_tools(&self) -> anyhow::Result<Vec<McpToolSpec>>;
    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> anyhow::Result<McpCallResult>;
    async fn shutdown(&self) -> anyhow::Result<()>;
}

fn parse_headers(
    headers: &BTreeMap<String, String>,
) -> anyhow::Result<HashMap<reqwest::header::HeaderName, reqwest::header::HeaderValue>> {
    let mut parsed = HashMap::with_capacity(headers.len());
    for (k, v) in headers {
        let name = reqwest::header::HeaderName::from_bytes(k.as_bytes())
            .with_context(|| format!("Invalid HTTP header name '{k}'"))?;
        let value = reqwest::header::HeaderValue::from_str(v)
            .with_context(|| format!("Invalid HTTP header value for '{k}'"))?;
        parsed.insert(name, value);
    }
    Ok(parsed)
}

#[derive(Debug)]
pub struct SseTransportError(String);

impl std::fmt::Display for SseTransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SseTransportError {}

#[derive(Debug)]
struct SseAuthRequiredError {
    sse_url: String,
    www_authenticate: Option<String>,
}

impl std::fmt::Display for SseAuthRequiredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SSE endpoint {} returned HTTP 401 Unauthorized",
            self.sse_url
        )
    }
}

impl std::error::Error for SseAuthRequiredError {}

struct SseFrame {
    event: Option<String>,
    data: String,
}

struct SseFrameDecoder {
    buf: Vec<u8>,
    current_event: Option<String>,
    current_data: Vec<String>,
}

impl SseFrameDecoder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            current_event: None,
            current_data: Vec::new(),
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn next_frame(&mut self) -> Option<SseFrame> {
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            let line_raw = String::from_utf8_lossy(&line_bytes);
            let line = line_raw.trim_end_matches(['\r', '\n']);

            if line.is_empty() {
                if self.current_event.is_some() || !self.current_data.is_empty() {
                    let frame = SseFrame {
                        event: self.current_event.take(),
                        data: self.current_data.join("\n"),
                    };
                    self.current_data.clear();
                    return Some(frame);
                }
                continue;
            }

            if line.starts_with(':') {
                continue;
            }

            if let Some(rest) = line.strip_prefix("event:") {
                self.current_event = Some(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                self.current_data
                    .push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
            }
        }
        None
    }
}

async fn get_optional_bearer_token(
    auth_manager: Option<&Arc<Mutex<AuthorizationManager>>>,
) -> Result<Option<String>, SseTransportError> {
    let Some(mgr) = auth_manager else {
        return Ok(None);
    };
    let guard = mgr.lock().await;
    match guard.get_access_token().await {
        Ok(tok) => Ok(Some(tok)),
        Err(AuthError::AuthorizationRequired) => Ok(None),
        Err(e) => Err(SseTransportError(format!("OAuth token error: {e}"))),
    }
}

async fn refresh_bearer_token(
    auth_manager: &Arc<Mutex<AuthorizationManager>>,
) -> Result<Option<String>, SseTransportError> {
    let guard = auth_manager.lock().await;
    match guard.refresh_token().await {
        Ok(resp) => {
            let val = serde_json::to_value(&resp).map_err(|e| {
                SseTransportError(format!("Failed to serialize refreshed token: {e}"))
            })?;
            let token = val
                .get("access_token")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| {
                    SseTransportError("Refreshed token missing access_token".to_string())
                })?;
            Ok(Some(token))
        }
        Err(AuthError::AuthorizationRequired | AuthError::TokenRefreshRejected(_)) => Ok(None),
        Err(e) => Err(SseTransportError(format!("OAuth refresh failed: {e}"))),
    }
}

async fn send_sse_request(
    headers: &HashMap<reqwest::header::HeaderName, reqwest::header::HeaderValue>,
    auth_manager: Option<&Arc<Mutex<AuthorizationManager>>>,
    action: &str,
    build_req: impl Fn() -> reqwest::RequestBuilder,
) -> Result<reqwest::Response, SseTransportError> {
    let token = get_optional_bearer_token(auth_manager).await?;

    let prepare = |tok: Option<&str>| {
        let mut req = build_req();
        for (k, v) in headers {
            req = req.header(k, v);
        }
        if let Some(t) = tok {
            req = req.bearer_auth(t);
        }
        req
    };

    let mut resp = prepare(token.as_deref())
        .send()
        .await
        .map_err(|e| SseTransportError(format!("{action} failed: {e}")))?;

    if resp.status() == reqwest::StatusCode::UNAUTHORIZED
        && token.is_some()
        && let Some(mgr) = auth_manager
        && let Some(fresh_tok) = refresh_bearer_token(mgr).await?
    {
        resp = prepare(Some(&fresh_tok))
            .send()
            .await
            .map_err(|e| SseTransportError(format!("{action} retry failed: {e}")))?;
    }

    Ok(resp)
}

pub struct SseClientTransport {
    client: reqwest::Client,
    endpoint_url: reqwest::Url,
    headers: HashMap<reqwest::header::HeaderName, reqwest::header::HeaderValue>,
    auth_manager: Option<Arc<Mutex<AuthorizationManager>>>,
    rx: mpsc::Receiver<ServerJsonRpcMessage>,
    reader_task: Option<JoinHandle<()>>,
}

impl Drop for SseClientTransport {
    fn drop(&mut self) {
        if let Some(handle) = self.reader_task.take() {
            handle.abort();
        }
    }
}

impl SseClientTransport {
    pub async fn connect(
        client: reqwest::Client,
        sse_url: &str,
        headers: HashMap<reqwest::header::HeaderName, reqwest::header::HeaderValue>,
        auth_manager: Option<Arc<Mutex<AuthorizationManager>>>,
    ) -> anyhow::Result<Self> {
        let base_url =
            reqwest::Url::parse(sse_url).with_context(|| format!("Invalid SSE URL '{sse_url}'"))?;

        let resp = send_sse_request(
            &headers,
            auth_manager.as_ref(),
            &format!("Failed to connect SSE stream at {sse_url}"),
            || {
                client
                    .get(base_url.clone())
                    .header(reqwest::header::ACCEPT, "text/event-stream")
            },
        )
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

        if resp.status() == reqwest::StatusCode::UNAUTHORIZED {
            let www_authenticate = resp
                .headers()
                .get(reqwest::header::WWW_AUTHENTICATE)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            return Err(anyhow::Error::new(SseAuthRequiredError {
                sse_url: sse_url.to_string(),
                www_authenticate,
            }));
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("SSE endpoint {sse_url} returned HTTP {status}: {body}");
        }

        let mut byte_stream = resp.bytes_stream();
        let mut decoder = SseFrameDecoder::new();
        let endpoint_url = loop {
            if let Some(frame) = decoder.next_frame() {
                if frame.event.as_deref() == Some("endpoint") && !frame.data.trim().is_empty() {
                    break base_url.join(frame.data.trim()).with_context(|| {
                        format!(
                            "Failed to resolve SSE endpoint '{}' against '{}'",
                            frame.data.trim(),
                            base_url
                        )
                    })?;
                }
                continue;
            }

            let Some(chunk_res) = byte_stream.next().await else {
                anyhow::bail!("SSE stream at {sse_url} closed before emitting 'endpoint' event");
            };
            let chunk = chunk_res.context("Error reading initial SSE endpoint event")?;
            decoder.push(&chunk);
        };

        let (tx, rx) = mpsc::channel(64);
        let sse_url_owned = sse_url.to_string();
        let reader_task = tokio::spawn(async move {
            loop {
                while let Some(frame) = decoder.next_frame() {
                    let is_message = frame.event.as_deref().is_none_or(|ev| ev == "message");
                    if !is_message || frame.data.trim().is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<ServerJsonRpcMessage>(&frame.data) {
                        Ok(msg) => {
                            if tx.send(msg).await.is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            crate::logging::log_warn(&format!(
                                "Ignoring malformed SSE JSON-RPC message from {sse_url_owned}: {e}"
                            ));
                        }
                    }
                }

                match byte_stream.next().await {
                    Some(Ok(chunk)) => decoder.push(&chunk),
                    Some(Err(e)) => {
                        crate::logging::log_warn(&format!(
                            "SSE stream error from {sse_url_owned}: {e}"
                        ));
                        break;
                    }
                    None => break,
                }
            }
        });

        Ok(Self {
            client,
            endpoint_url,
            headers,
            auth_manager,
            rx,
            reader_task: Some(reader_task),
        })
    }
}

impl Transport<RoleClient> for SseClientTransport {
    type Error = SseTransportError;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        let client = self.client.clone();
        let endpoint_url = self.endpoint_url.clone();
        let headers = self.headers.clone();
        let auth_manager = self.auth_manager.clone();

        async move {
            let body = serde_json::to_vec(&item)
                .map_err(|e| SseTransportError(format!("Failed to serialize MCP message: {e}")))?;

            let resp = send_sse_request(&headers, auth_manager.as_ref(), "SSE POST", || {
                client
                    .post(endpoint_url.clone())
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(body.clone())
            })
            .await?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                return Err(SseTransportError(format!(
                    "SSE POST returned HTTP {status}: {err_body}"
                )));
            }

            Ok(())
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        self.rx.recv().await
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.rx.close();
        if let Some(handle) = self.reader_task.take() {
            handle.abort();
        }
        Ok(())
    }
}

pub struct RmcpConnection {
    name: String,
    peer: Peer<RoleClient>,
    service: Mutex<Option<RunningService<RoleClient, ClientConfig>>>,
}

fn default_client_config() -> ClientConfig {
    ClientConfig::new(
        ClientCapabilities::default(),
        Implementation::new("illustrious-manager", env!("CARGO_PKG_VERSION")),
    )
}

fn default_lifecycle_mode() -> ClientLifecycleMode {
    ClientLifecycleMode::Auto {
        preferred_versions: vec![
            ProtocolVersion::V_2026_07_28,
            ProtocolVersion::V_2025_11_25,
            ProtocolVersion::V_2025_06_18,
            ProtocolVersion::V_2025_03_26,
            ProtocolVersion::V_2024_11_05,
        ],
        legacy_version: Some(ProtocolVersion::V_2025_11_25),
    }
}

const DEFAULT_PKCE_TIMEOUT_SECS: u64 = 180;

fn effective_connect_timeout(cfg: &McpServerConfig) -> Duration {
    let default_secs = if cfg
        .oauth
        .as_ref()
        .is_some_and(|o| o.grant_type.as_deref() != Some("client_credentials"))
    {
        DEFAULT_PKCE_TIMEOUT_SECS
    } else {
        DEFAULT_MCP_TIMEOUT_SECS
    };
    Duration::from_secs(cfg.timeout_secs.unwrap_or(default_secs))
}

impl RmcpConnection {
    pub async fn connect(
        server_name: &str,
        config: &McpServerConfig,
        token_dir: PathBuf,
    ) -> anyhow::Result<Self> {
        let client_cfg = default_client_config();
        let lifecycle = default_lifecycle_mode();
        let pkce_timeout = effective_connect_timeout(config);

        let service = match &config.transport {
            McpTransportConfig::Stdio { command, args, env } => {
                let mut cmd = tokio::process::Command::new(command);
                cmd.args(args);
                cmd.envs(env);
                cmd.kill_on_drop(true);

                let (transport, stderr) = TokioChildProcess::builder(cmd)
                    .stderr(Stdio::piped())
                    .spawn()
                    .with_context(|| format!("Failed to spawn MCP stdio server '{server_name}'"))?;

                if let Some(stderr) = stderr {
                    let name = server_name.to_string();
                    tokio::spawn(async move {
                        let mut reader = BufReader::new(stderr);
                        let mut buf = Vec::new();
                        loop {
                            buf.clear();
                            match reader.read_until(b'\n', &mut buf).await {
                                Ok(0) => break,
                                Ok(_) => {
                                    let line = String::from_utf8_lossy(&buf);
                                    let trimmed = line.trim_end_matches(['\r', '\n']);
                                    crate::logging::log_warn(&format!(
                                        "MCP server '{name}' stderr: {trimmed}"
                                    ));
                                }
                                Err(e) => {
                                    crate::logging::log_warn(&format!(
                                        "Error reading MCP server '{name}' stderr: {e}"
                                    ));
                                    break;
                                }
                            }
                        }
                    });
                }

                client_cfg
                    .serve_with_lifecycle(transport, lifecycle)
                    .await
                    .with_context(|| {
                        format!("Failed to initialize MCP stdio server '{server_name}'")
                    })?
            }
            McpTransportConfig::StreamableHttp { url, headers } => {
                let parsed_headers = parse_headers(headers)?;
                let http_client = crate::backend::build_http_client()?;
                let transport_cfg = StreamableHttpClientTransportConfig::with_uri(url.as_str())
                    .custom_headers(parsed_headers);

                if let Some(oauth) = &config.oauth {
                    let auth_manager =
                        auth::build_auth_manager(server_name, url, oauth, token_dir.clone())
                            .await?;
                    let auth_client = AuthClient::new(http_client.clone(), auth_manager);
                    let transport = StreamableHttpClientTransport::with_client(
                        auth_client,
                        transport_cfg.clone(),
                    );
                    match client_cfg.serve_with_lifecycle(transport, lifecycle).await {
                        Ok(service) => service,
                        Err(err)
                            if err.is_authorization_required()
                                && oauth.grant_type.as_deref() != Some("client_credentials") =>
                        {
                            let challenge = err.auth_challenge().map(str::to_string);
                            let fresh_mgr =
                                auth::new_auth_manager(server_name, url, token_dir).await?;
                            let authorized_mgr = auth::run_pkce_auth_flow(
                                server_name,
                                fresh_mgr,
                                oauth,
                                challenge.as_deref(),
                                pkce_timeout,
                            )
                            .await?;
                            let retry_auth_client = AuthClient::new(http_client, authorized_mgr);
                            let retry_transport = StreamableHttpClientTransport::with_client(
                                retry_auth_client,
                                transport_cfg,
                            );
                            default_client_config()
                                .serve_with_lifecycle(retry_transport, default_lifecycle_mode())
                                .await
                                .with_context(|| {
                                    format!(
                                        "Failed to initialize MCP HTTP server '{server_name}' after OAuth authorization"
                                    )
                                })?
                        }
                        Err(err) => {
                            return Err(err).with_context(|| {
                                format!("Failed to initialize MCP HTTP server '{server_name}'")
                            });
                        }
                    }
                } else {
                    let transport =
                        StreamableHttpClientTransport::with_client(http_client, transport_cfg);
                    client_cfg
                        .serve_with_lifecycle(transport, lifecycle)
                        .await
                        .with_context(|| {
                            format!("Failed to initialize MCP HTTP server '{server_name}'")
                        })?
                }
            }
            McpTransportConfig::Sse { url, headers } => {
                let parsed_headers = parse_headers(headers)?;
                let http_client = crate::backend::build_http_client()?;
                let auth_manager = if let Some(oauth) = &config.oauth {
                    let mgr = auth::build_auth_manager(server_name, url, oauth, token_dir.clone())
                        .await?;
                    Some(Arc::new(Mutex::new(mgr)))
                } else {
                    None
                };

                let transport = match SseClientTransport::connect(
                    http_client.clone(),
                    url,
                    parsed_headers.clone(),
                    auth_manager,
                )
                .await
                {
                    Ok(t) => t,
                    Err(err) => {
                        if let Some(auth_req) = err.downcast_ref::<SseAuthRequiredError>()
                            && let Some(oauth) = &config.oauth
                            && oauth.grant_type.as_deref() != Some("client_credentials")
                        {
                            let fresh_mgr =
                                auth::new_auth_manager(server_name, url, token_dir).await?;
                            let authorized_mgr = auth::run_pkce_auth_flow(
                                server_name,
                                fresh_mgr,
                                oauth,
                                auth_req.www_authenticate.as_deref(),
                                pkce_timeout,
                            )
                            .await?;
                            SseClientTransport::connect(
                                http_client,
                                url,
                                parsed_headers,
                                Some(Arc::new(Mutex::new(authorized_mgr))),
                            )
                            .await?
                        } else {
                            return Err(err);
                        }
                    }
                };
                client_cfg
                    .serve_with_lifecycle(transport, lifecycle)
                    .await
                    .with_context(|| {
                        format!("Failed to initialize MCP SSE server '{server_name}'")
                    })?
            }
        };

        let peer = service.peer().clone();
        Ok(Self {
            name: server_name.to_string(),
            peer,
            service: Mutex::new(Some(service)),
        })
    }
}

fn map_rmcp_content(block: RmcpContentBlock) -> McpContent {
    match block {
        RmcpContentBlock::Text(text) => McpContent::Text(text.text),
        RmcpContentBlock::Image(img) => McpContent::Image {
            media_type: img.mime_type,
            data: img.data,
        },
        RmcpContentBlock::Audio(audio) => McpContent::Audio {
            mime_type: audio.mime_type,
        },
        RmcpContentBlock::Resource(emb) => match emb.resource {
            ResourceContents::TextResourceContents {
                uri,
                mime_type,
                text,
                ..
            } => McpContent::Resource {
                uri,
                text: Some(text),
                mime_type,
            },
            ResourceContents::BlobResourceContents { uri, mime_type, .. } => McpContent::Resource {
                uri,
                text: None,
                mime_type,
            },
            other => McpContent::Other(format!("{other:?}")),
        },
        RmcpContentBlock::ResourceLink(res) => McpContent::Resource {
            uri: res.uri,
            text: res.description,
            mime_type: res.mime_type,
        },
        other => McpContent::Other(format!("{other:?}")),
    }
}

#[async_trait]
impl McpConnection for RmcpConnection {
    fn server_name(&self) -> &str {
        &self.name
    }

    async fn list_tools(&self) -> anyhow::Result<Vec<McpToolSpec>> {
        let tools = self
            .peer
            .list_all_tools()
            .await
            .with_context(|| format!("Failed to list tools for MCP server '{}'", self.name))?;
        Ok(tools
            .into_iter()
            .map(|t| McpToolSpec {
                name: t.name.into_owned(),
                description: t.description.map(|d| d.into_owned()),
                input_schema: serde_json::Value::Object((*t.input_schema).clone()),
            })
            .collect())
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> anyhow::Result<McpCallResult> {
        let mut params = CallToolRequestParams::new(name.to_string());
        match arguments {
            serde_json::Value::Object(map) => {
                params = params.with_arguments(map);
            }
            serde_json::Value::Null => {}
            other => {
                anyhow::bail!("MCP tool '{name}' arguments must be a JSON object, got {other}");
            }
        }

        let res =
            self.peer.call_tool(params).await.with_context(|| {
                format!("MCP tool '{name}' call failed on server '{}'", self.name)
            })?;

        let mut content: Vec<McpContent> = res.content.into_iter().map(map_rmcp_content).collect();
        if content.is_empty()
            && let Some(structured) = res.structured_content
        {
            content.push(McpContent::Text(structured.to_string()));
        }

        Ok(McpCallResult {
            content,
            is_error: res.is_error.unwrap_or(false),
        })
    }

    async fn shutdown(&self) -> anyhow::Result<()> {
        let service = self.service.lock().await.take();
        if let Some(svc) = service {
            svc.cancel()
                .await
                .with_context(|| format!("Failed to shut down MCP server '{}'", self.name))?;
        }
        Ok(())
    }
}

pub struct McpManager {
    connections: Vec<Arc<dyn McpConnection>>,
    tools: Vec<(Arc<dyn McpConnection>, McpToolSpec)>,
}

impl McpManager {
    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>) -> Self {
        Self::connect_all_with_token_dir(servers, auth::default_token_dir()).await
    }

    pub async fn connect_all_with_token_dir(
        servers: &BTreeMap<String, McpServerConfig>,
        token_dir: PathBuf,
    ) -> Self {
        Self::connect_all_with(servers, move |name, cfg| {
            let dir = token_dir.clone();
            async move {
                let conn = RmcpConnection::connect(&name, &cfg, dir).await?;
                Ok(Arc::new(conn) as Arc<dyn McpConnection>)
            }
        })
        .await
    }

    pub async fn connect_all_with<F, Fut>(
        servers: &BTreeMap<String, McpServerConfig>,
        mut connector: F,
    ) -> Self
    where
        F: FnMut(String, McpServerConfig) -> Fut,
        Fut: Future<Output = anyhow::Result<Arc<dyn McpConnection>>>,
    {
        let futs: Vec<_> = servers
            .iter()
            .map(|(name, cfg)| {
                let name = name.clone();
                let timeout = effective_connect_timeout(cfg);
                let conn_fut = connector(name.clone(), cfg.clone());
                async move {
                    let result = tokio::time::timeout(timeout, async {
                        let conn = conn_fut.await?;
                        let specs = conn.list_tools().await?;
                        Ok::<_, anyhow::Error>((conn, specs))
                    })
                    .await;
                    (name, result)
                }
            })
            .collect();

        let outcomes = futures::future::join_all(futs).await;

        let mut connections = Vec::new();
        let mut tools = Vec::new();
        for (name, outcome) in outcomes {
            match outcome {
                Ok(Ok((conn, specs))) => {
                    for spec in specs {
                        tools.push((Arc::clone(&conn), spec));
                    }
                    connections.push(conn);
                }
                Ok(Err(e)) => {
                    crate::logging::log_warn(&format!(
                        "Skipping MCP server '{name}' due to connection error: {e:#}"
                    ));
                }
                Err(_) => {
                    crate::logging::log_warn(&format!(
                        "Skipping MCP server '{name}': connection timed out"
                    ));
                }
            }
        }

        Self { connections, tools }
    }

    pub fn connected_servers(&self) -> Vec<String> {
        self.connections
            .iter()
            .map(|c| c.server_name().to_string())
            .collect()
    }

    pub fn tools(&self) -> Vec<Box<dyn Tool>> {
        self.tools
            .iter()
            .map(|(conn, spec)| {
                Box::new(crate::tools::mcp::McpTool::new(
                    Arc::clone(conn),
                    spec.clone(),
                )) as Box<dyn Tool>
            })
            .collect()
    }

    pub async fn shutdown(&self) {
        let futs = self.connections.iter().map(|conn| async move {
            if let Err(e) = conn.shutdown().await {
                crate::logging::log_warn(&format!(
                    "Error shutting down MCP server '{}': {e:#}",
                    conn.server_name()
                ));
            }
        });
        futures::future::join_all(futs).await;
    }
}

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
                                    "resultType": "complete",
                                    "supportedVersions": ["2026-07-28"],
                                    "capabilities": {"tools": {}},
                                    "ttlMs": 0,
                                    "cacheScope": "private",
                                    "_meta": {
                                        "io.modelcontextprotocol/serverInfo": {
                                            "name": "http26",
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

    #[tokio::test]
    async fn stdio_transport_keeps_stderr_pipe_open_after_invalid_utf8_bytes() {
        let dir = tempfile::TempDir::new().expect("create temp dir");
        let bin_path = dir.path().join("mock_stdio_mcp");
        let fixture_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("mock_stdio_mcp.rs");
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let status = tokio::process::Command::new(rustc)
            .arg(&fixture_src)
            .arg("-o")
            .arg(&bin_path)
            .status()
            .await
            .expect("invoke rustc for mock_stdio_mcp fixture");
        assert!(status.success(), "compiling mock_stdio_mcp fixture failed");

        let mut servers = BTreeMap::new();
        servers.insert(
            "utf8_stdio".to_string(),
            McpServerConfig {
                transport: McpTransportConfig::Stdio {
                    command: bin_path.to_string_lossy().into_owned(),
                    args: vec![],
                    env: Default::default(),
                },
                timeout_secs: Some(5),
                oauth: None,
            },
        );

        let manager = McpManager::connect_all(&servers).await;
        assert_eq!(manager.connected_servers(), vec!["utf8_stdio"]);

        let tools = manager.tools();
        let probe = find_tool(&tools, "mcp__utf8_stdio__probe_stderr");
        let result = probe
            .execute(serde_json::json!({}))
            .await
            .expect("probe_stderr tool call should succeed");

        assert!(
            !result.is_error,
            "child stderr pipe must stay open after invalid UTF-8 bytes, got: {:?}",
            result.content
        );
        assert_eq!(
            result.content,
            vec![ContentBlock::Text("stderr-ok".to_string())]
        );

        manager.shutdown().await;
    }
}
