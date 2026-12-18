use std::sync::Arc;

use futures::StreamExt;
use tokio::sync::Mutex as TokioMutex;

use crate::backend::BackendFactory;
use crate::config::{ConfirmationMode, ToolsConfig};
use crate::session::Session;
use crate::tools::ToolRegistry;
use crate::types::{AgentEvent, RequestConfig};

use super::Agent;

/// Outcome of a headless sub-agent run.
pub struct HeadlessOutcome {
    pub text: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub is_error: bool,
    pub error_message: Option<String>,
}

/// Drive an `Agent` to completion without a human in the loop.
///
/// Any `ToolConfirmationRequired` event causes an immediate error — sub-agents
/// must be configured with a confirmation mode that does not require human input.
pub async fn run_headless(agent: &Agent, prompt: String) -> HeadlessOutcome {
    let stream = match agent.send(prompt, None, None).await {
        Ok(s) => s,
        Err(e) => {
            return HeadlessOutcome {
                text: String::new(),
                input_tokens: 0,
                output_tokens: 0,
                is_error: true,
                error_message: Some(e.to_string()),
            };
        }
    };

    let mut stream = stream;
    let mut text = String::new();
    let mut input_tokens: u32 = 0;
    let mut output_tokens: u32 = 0;
    let mut is_error = false;
    let mut error_message: Option<String> = None;

    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::TokenReceived(t) => text.push_str(&t),
            AgentEvent::ResponseComplete(_) => {}
            AgentEvent::ToolUseReceived { .. } => {}
            AgentEvent::ToolResult { .. } => {}
            AgentEvent::ToolConfirmationRequired { name, .. } => {
                is_error = true;
                error_message = Some(format!(
                    "Sub-agent required confirmation for tool '{name}' but no human is present. \
                     Set a less restrictive confirmation mode for the sub-agent."
                ));
                break;
            }
            AgentEvent::Error(msg) => {
                is_error = true;
                error_message = Some(msg);
                break;
            }
            AgentEvent::Retrying(_) => {}
            AgentEvent::Usage {
                input_tokens: it,
                output_tokens: ot,
                ..
            } => {
                input_tokens = input_tokens.max(it);
                output_tokens = output_tokens.saturating_add(ot);
            }
            AgentEvent::SubAgentUsage { .. } => {}
            AgentEvent::Interrupted { .. } => {}
            AgentEvent::Warn(_) => {}
            AgentEvent::ThinkingReceived(_) => {}
            AgentEvent::CompactionComplete { .. } => {}
            AgentEvent::AutoCompactTriggered { .. } => {}
            AgentEvent::BashCommandComplete { .. } => {}
        }
    }

    HeadlessOutcome {
        text,
        input_tokens,
        output_tokens,
        is_error,
        error_message,
    }
}

/// Returns the stricter of two confirmation modes.
///
/// Strictness ordering: `Always` > `WriteOnly` > `Never`.
/// The sub-agent can never be more permissive than the parent.
pub fn clamp_confirmation(
    parent: &ConfirmationMode,
    requested: Option<&ConfirmationMode>,
) -> ConfirmationMode {
    let requested = match requested {
        Some(r) => r,
        None => return parent.clone(),
    };

    match (parent, requested) {
        (ConfirmationMode::Always, _) => ConfirmationMode::Always,
        (ConfirmationMode::WriteOnly, ConfirmationMode::Always) => ConfirmationMode::Always,
        (ConfirmationMode::WriteOnly, _) => ConfirmationMode::WriteOnly,
        (ConfirmationMode::Never, ConfirmationMode::Always) => ConfirmationMode::Always,
        (ConfirmationMode::Never, ConfirmationMode::WriteOnly) => ConfirmationMode::WriteOnly,
        (ConfirmationMode::Never, ConfirmationMode::Never) => ConfirmationMode::Never,
    }
}

/// Builds a fresh `ToolRegistry` for a sub-agent.
///
/// The closure receives the sub-agent's session so that session-bound tools
/// (e.g. task tools) are wired to the sub-agent rather than the parent.
pub type RegistryBuilder =
    Box<dyn Fn(Arc<tokio::sync::Mutex<Session>>) -> anyhow::Result<ToolRegistry> + Send + Sync>;

/// Factory used by `AgentTool` to spawn independent sub-agents.
pub struct AgentSpawner {
    pub factory: Arc<BackendFactory>,
    pub app_config: Arc<crate::config::AppConfig>,
    pub registry_builder: RegistryBuilder,
    pub parent_confirmation: ConfirmationMode,
    pub skills: std::collections::HashMap<String, std::path::PathBuf>,
    pub chat_mode: crate::types::ChatMode,
}

impl AgentSpawner {
    pub async fn spawn(
        &self,
        role: &str,
        confirmation: ConfirmationMode,
        tool_allowlist: Option<&[String]>,
        prompt: String,
    ) -> HeadlessOutcome {
        let tool_config = ToolsConfig {
            confirmation,
            ..self.app_config.tools.clone()
        };

        let selection = match self.factory.for_role(role).await {
            Ok(s) => s,
            Err(e) => {
                return HeadlessOutcome {
                    text: String::new(),
                    input_tokens: 0,
                    output_tokens: 0,
                    is_error: true,
                    error_message: Some(format!("Failed to resolve role '{role}': {e}")),
                };
            }
        };

        let session = match Session::new(None, self.app_config.sessions_dir.clone()).await {
            Ok(s) => Arc::new(tokio::sync::Mutex::new(s)),
            Err(e) => {
                return HeadlessOutcome {
                    text: String::new(),
                    input_tokens: 0,
                    output_tokens: 0,
                    is_error: true,
                    error_message: Some(format!("Failed to create sub-agent session: {e}")),
                };
            }
        };

        let registry = match (self.registry_builder)(Arc::clone(&session)) {
            Ok(r) => r,
            Err(e) => {
                return HeadlessOutcome {
                    text: String::new(),
                    input_tokens: 0,
                    output_tokens: 0,
                    is_error: true,
                    error_message: Some(format!("Failed to build sub-agent registry: {e}")),
                };
            }
        };

        let registry = if self.chat_mode.is_on() {
            registry.into_chat_compatible()
        } else if let Some(allowlist) = tool_allowlist {
            registry.into_filtered(allowlist)
        } else {
            registry
        };

        let agent = match spawn_agent(
            selection,
            &tool_config,
            &self.app_config.retry,
            session,
            registry,
        )
        .await
        {
            Ok(a) => a.with_thinking(self.app_config.thinking.clone()),
            Err(e) => {
                return HeadlessOutcome {
                    text: String::new(),
                    input_tokens: 0,
                    output_tokens: 0,
                    is_error: true,
                    error_message: Some(format!("Failed to spawn sub-agent: {e}")),
                };
            }
        };

        let agent = match agent.with_context_files() {
            Ok(a) => a,
            Err(e) => {
                return HeadlessOutcome {
                    text: String::new(),
                    input_tokens: 0,
                    output_tokens: 0,
                    is_error: true,
                    error_message: Some(format!("Failed to load context files: {e}")),
                };
            }
        };

        let agent = agent.with_skills(&self.skills);
        run_headless(&agent, prompt).await
    }
}

/// Constructs an `Agent` from a resolved `BackendSelection`, tool config,
/// and pre-built `ToolRegistry` + `Session`. Callers resolve the selection
/// via `BackendFactory::for_role()` (or build one directly with a fake
/// backend for testing) before calling this.
pub async fn spawn_agent(
    selection: crate::backend::BackendSelection,
    tool_config: &ToolsConfig,
    retry_config: &crate::config::RetryConfig,
    session: Arc<TokioMutex<Session>>,
    tools: ToolRegistry,
) -> anyhow::Result<Agent> {
    let request_config = RequestConfig {
        model: selection.model,
        max_tokens: selection.max_tokens,
        tools: tools.definitions(),
        ..Default::default()
    };
    Ok(Agent::new(selection.backend, request_config, session)
        .await
        .with_tools(tools)
        .with_tool_config(tool_config)
        .with_compaction_config(&crate::config::CompactionConfig::default())
        .with_retry_config(retry_config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::LlmBackend;
    use crate::types::{BoxStream, ChatMode, Message, StreamEvent};
    use anyhow::Result;
    use async_trait::async_trait;
    use futures::StreamExt;

    #[test]
    fn spawner_chat_mode_filters_write_tools_from_registry() {
        let chat_mode = ChatMode::new(true);
        let mut registry = ToolRegistry::new();
        registry
            .register(Box::new(crate::tools::bash::BashTool::new(
                vec![],
                vec![],
                std::path::PathBuf::from("/tmp"),
                crate::config::ConfirmationMode::Never,
                Box::new(|_| true),
                chat_mode.clone(),
            )))
            .expect("register bash");
        registry
            .register(Box::new(crate::tools::edit_file::EditFile::new(
                crate::tools::sandbox::SandboxPolicy::new(std::path::Path::new("/tmp")),
                std::sync::Arc::default(),
            )))
            .expect("register edit_file");
        registry
            .register(Box::new(crate::tools::write_file::WriteFileTool::new(
                crate::tools::sandbox::SandboxPolicy::new(std::path::Path::new("/tmp")),
                std::sync::Arc::default(),
            )))
            .expect("register write_file");
        registry
            .register(Box::new(crate::tools::search::SearchTool::new(
                std::path::PathBuf::from("/tmp"),
            )))
            .expect("register search");
        registry
            .register(Box::new(crate::tools::skill::SkillTool::new(
                &std::collections::HashMap::new(),
            )))
            .expect("register skill");

        let all_names = registry.tool_names();
        assert!(all_names.contains(&"bash".to_string()));
        assert!(all_names.contains(&"edit_file".to_string()));
        assert!(all_names.contains(&"write_file".to_string()));
        assert!(all_names.contains(&"search".to_string()));

        let registry = registry.into_chat_compatible();

        let remaining = registry.tool_names();
        assert!(
            remaining.contains(&"bash".to_string()),
            "bash should remain available in chat mode (as restricted read-only)"
        );
        assert!(
            !remaining.contains(&"edit_file".to_string()),
            "edit_file should be filtered out in chat mode"
        );
        assert!(
            !remaining.contains(&"write_file".to_string()),
            "write_file should be filtered out in chat mode"
        );
        assert!(
            remaining.contains(&"search".to_string()),
            "search should remain in chat mode"
        );
        assert!(
            remaining.contains(&"skill".to_string()),
            "skill should remain in chat mode"
        );
        assert!(chat_mode.is_on());
    }

    #[test]
    fn spawner_chat_mode_off_keeps_all_tools() {
        let chat_mode = ChatMode::new(false);
        let mut registry = ToolRegistry::new();
        registry
            .register(Box::new(crate::tools::bash::BashTool::new(
                vec![],
                vec![],
                std::path::PathBuf::from("/tmp"),
                crate::config::ConfirmationMode::Never,
                Box::new(|_| true),
                chat_mode.clone(),
            )))
            .expect("register bash");

        assert!(!chat_mode.is_on());
        let names = registry.tool_names();
        assert!(
            names.contains(&"bash".to_string()),
            "bash should be present when chat mode is off"
        );
    }

    #[tokio::test]
    async fn run_headless_absorbs_retrying_without_error() {
        use futures::channel::mpsc;

        // Simulate the run_headless event loop with a Retrying event in the stream.
        // Verifies that Retrying does not set is_error, does not break the loop,
        // and text accumulates across the retry boundary.
        let (tx, rx) = mpsc::unbounded::<AgentEvent>();
        let _ = tx.unbounded_send(AgentEvent::TokenReceived("partial".to_string()));
        let _ = tx.unbounded_send(AgentEvent::Retrying("max tokens exceeded".to_string()));
        let _ = tx.unbounded_send(AgentEvent::TokenReceived("recovered".to_string()));
        let _ = tx.unbounded_send(AgentEvent::ResponseComplete("recovered".to_string()));
        drop(tx);

        let mut stream = Box::pin(rx) as futures::stream::BoxStream<AgentEvent>;
        let mut text = String::new();
        let mut is_error = false;
        let mut error_message: Option<String> = None;

        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::TokenReceived(t) => text.push_str(&t),
                AgentEvent::ResponseComplete(_) => {}
                AgentEvent::Retrying(_) => {}
                AgentEvent::Error(msg) => {
                    is_error = true;
                    error_message = Some(msg);
                    break;
                }
                _ => {}
            }
        }

        assert!(!is_error, "Retrying must not set is_error");
        assert!(
            error_message.is_none(),
            "Retrying must not set error_message"
        );
        assert_eq!(
            text, "partialrecovered",
            "text should accumulate across retry boundary"
        );
    }

    #[tokio::test]
    async fn spawn_rejects_undefined_role_without_creating_session_db() {
        use std::collections::BTreeMap;

        use crate::config::{AppConfig, CompactionConfig, OllamaConfig, RetryConfig, VertexConfig};

        let temp = tempfile::TempDir::new().expect("temp dir");
        let mut config = AppConfig {
            backend: "ollama".to_string(),
            sessions_dir: temp.path().to_path_buf(),
            vertex: VertexConfig {
                project: "test-project".to_string(),
                region: "us-east5".to_string(),
                model: "claude-sonnet-4-20250514".to_string(),
                max_tokens: None,
            },
            zai: None,
            ollama: Some(OllamaConfig {
                api_key: "test-key".to_string(),
                model: "gpt-oss:120b".to_string(),
                base_url: "http://127.0.0.1:1/api/chat".to_string(),
                max_tokens: None,
            }),
            openai_compat: None,
            opencode_go: None,
            anthropic: None,
            tools: ToolsConfig::default(),
            models: BTreeMap::new(),
            thinking: None,
            compaction: CompactionConfig::default(),
            retry: RetryConfig::default(),
            mcp_servers: BTreeMap::new(),
        };
        config.normalize_back_compat();

        let spawner = AgentSpawner {
            factory: Arc::new(BackendFactory::new(config.clone())),
            app_config: Arc::new(config),
            registry_builder: Box::new(|_| Ok(ToolRegistry::new())),
            parent_confirmation: ConfirmationMode::Never,
            skills: std::collections::HashMap::new(),
            chat_mode: ChatMode::new(false),
        };

        let outcome = spawner
            .spawn(
                "nonexistent",
                ConfirmationMode::Never,
                None,
                "hello".to_string(),
            )
            .await;

        assert!(outcome.is_error, "undefined role must be an error");
        let error = outcome.error_message.expect("error message");
        assert!(
            error.contains("nonexistent"),
            "error should name the role: {error}"
        );
        assert!(
            error.contains("Available roles: default"),
            "error should list available roles: {error}"
        );
        let leftover = std::fs::read_dir(temp.path())
            .expect("read sessions dir")
            .count();
        assert_eq!(
            leftover, 0,
            "rejected role must fail before creating a session DB"
        );
    }

    /// Captures the `RequestConfig` seen by the backend per `send_message` call.
    #[derive(Clone)]
    struct RecordingBackend {
        seen_configs: Arc<TokioMutex<Vec<RequestConfig>>>,
    }

    impl RecordingBackend {
        fn new() -> Self {
            Self {
                seen_configs: Arc::new(TokioMutex::new(Vec::new())),
            }
        }

        async fn seen_session_ids(&self) -> Vec<String> {
            self.seen_configs
                .lock()
                .await
                .iter()
                .map(|c| c.session_id.clone())
                .collect()
        }
    }

    #[async_trait]
    impl LlmBackend for RecordingBackend {
        async fn send_message(
            &self,
            _messages: &[Message],
            config: &RequestConfig,
        ) -> Result<BoxStream<Result<StreamEvent>>> {
            self.seen_configs.lock().await.push(config.clone());
            Ok(Box::pin(futures::stream::iter(vec![
                Ok(StreamEvent::TextDelta("ok".to_string())),
                Ok(StreamEvent::Done),
            ])))
        }
    }

    #[tokio::test]
    async fn spawn_agent_send_stamps_each_agents_own_session_id() {
        let recording = RecordingBackend::new();
        let tool_config = ToolsConfig::default();
        let retry_config = crate::config::RetryConfig::default();

        let mut agents = Vec::new();
        let mut session_ids = Vec::new();
        for _ in 0..2 {
            let dir = tempfile::TempDir::new().expect("temp dir");
            let session = Session::new(None, dir.keep()).await.expect("session");
            session_ids.push(session.id.clone());
            let agent = spawn_agent(
                crate::backend::BackendSelection {
                    backend: Box::new(recording.clone()),
                    model: "test".to_string(),
                    max_tokens: 100,
                },
                &tool_config,
                &retry_config,
                Arc::new(TokioMutex::new(session)),
                ToolRegistry::new(),
            )
            .await
            .expect("spawn_agent should succeed");
            agents.push(agent);
        }

        for agent in &agents {
            let mut stream = agent
                .send("hi".to_string(), None, None)
                .await
                .expect("send should succeed");
            while stream.next().await.is_some() {}
        }

        let seen = recording.seen_session_ids().await;
        assert_eq!(
            seen.len(),
            2,
            "each spawned agent must have sent exactly once"
        );
        assert_eq!(
            seen[0], session_ids[0],
            "first agent must stamp its own session id"
        );
        assert_eq!(
            seen[1], session_ids[1],
            "second agent must stamp its own session id"
        );
        assert_ne!(
            seen[0], seen[1],
            "two spawned agents must capture distinct session ids"
        );
    }
}
