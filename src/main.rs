#![deny(clippy::print_stderr, clippy::print_stdout, clippy::dbg_macro)]

pub mod agent;
pub mod backend;
pub mod config;
pub mod context_files;
pub mod frontend;
pub mod logging;
pub mod mcp;
pub mod session;
pub mod timestamp;
pub mod tools;
pub mod types;

use anyhow::Result;
use clap::Parser;
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use agent::spawn_agent;
use backend::BackendFactory;
use logging::Logger;
use session::Session;
use tools::ToolRegistry;
use tools::agent::AgentTool;
use tools::bash::BashTool;
use tools::edit_file::EditFile;
use tools::image_viewer::ImageViewer;
use tools::path_lock::PathLocks;
use tools::sandbox::SandboxPolicy;
use tools::search::SearchTool;
use tools::skill::{SkillTool, discover_skills_from_env};
use tools::task::{CreateTaskTool, DeleteTaskTool, ListTasksTool, UpdateTaskTool};
use tools::write_file::WriteFileTool;

const DEFAULT_MAX_SCHEMA_RETRIES: u32 = 3;

#[derive(Parser)]
#[command(name = "illustrious-manager")]
#[command(about = "A TUI agent application for Claude on Vertex AI")]
struct Cli {
    prompt: Option<String>,

    #[arg(long)]
    project: Option<String>,

    #[arg(long)]
    region: Option<String>,

    #[arg(long)]
    model: Option<String>,

    #[arg(long, conflicts_with = "model")]
    role: Option<String>,

    #[arg(long)]
    single_shot: bool,

    #[arg(long, default_value = "text")]
    output_format: frontend::stdout::OutputFormat,

    #[arg(long)]
    json_schema: Option<String>,

    /// Maximum number of reprompt attempts when schema validation fails.
    /// 0 means validate once and fail immediately with no reprompts.
    #[arg(long, default_value_t = DEFAULT_MAX_SCHEMA_RETRIES)]
    max_schema_retries: u32,

    #[arg(long)]
    config: Option<PathBuf>,

    #[arg(long)]
    debug: bool,

    #[arg(long)]
    session_id: Option<String>,

    #[arg(long = "continue", conflicts_with = "session_id")]
    r#continue: bool,

    #[arg(long)]
    chat: bool,
}

#[derive(Debug)]
enum Mode {
    Repl {
        initial_prompt: Option<String>,
    },
    SingleShot {
        prompt: String,
        json_schema: Option<frontend::stdout::JsonSchema>,
        max_schema_retries: u32,
    },
}

fn determine_mode(cli: &Cli) -> Result<Mode> {
    if cli.single_shot {
        let prompt = cli.prompt.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "--single-shot requires a prompt argument.\n\nUsage: illustrious-manager --single-shot \"your prompt here\""
            )
        })?;

        let json_schema = if let Some(ref schema_str) = cli.json_schema {
            if cli.output_format != frontend::stdout::OutputFormat::Json {
                anyhow::bail!("--json-schema requires --output-format json");
            }
            let schema_value: serde_json::Value = serde_json::from_str(schema_str)
                .map_err(|e| anyhow::anyhow!("--json-schema is not valid JSON: {}", e))?;
            let validator = jsonschema::validator_for(&schema_value)
                .map_err(|e| anyhow::anyhow!("--json-schema failed to compile: {}", e))?;
            Some(frontend::stdout::JsonSchema {
                validator,
                raw: schema_str.clone(),
            })
        } else {
            None
        };

        Ok(Mode::SingleShot {
            prompt,
            json_schema,
            max_schema_retries: cli.max_schema_retries,
        })
    } else {
        if cli.output_format != frontend::stdout::OutputFormat::Text {
            anyhow::bail!("--output-format requires --single-shot");
        }
        if cli.json_schema.is_some() {
            anyhow::bail!("--json-schema requires --single-shot");
        }
        Ok(Mode::Repl {
            initial_prompt: cli.prompt.clone(),
        })
    }
}

fn resolve_startup_session_id(
    session_id: Option<&str>,
    continue_last: bool,
    sessions_dir: &Path,
) -> Result<Option<String>> {
    if continue_last {
        let sid = session::last::current_terminal_session_id()?;
        let resolved = session::last::resolve_last_session(sessions_dir, sid)?;
        return Ok(Some(resolved));
    }
    Ok(session_id.map(str::to_string))
}

#[cfg(unix)]
fn finalize_last_session(sessions_dir: &Path, session_id: &str, session_deleted: bool) {
    if !session_deleted {
        match session::last::current_terminal_session_id() {
            Ok(sid) => {
                if let Err(e) = session::last::write_last_session(sessions_dir, sid, session_id) {
                    logging::log_error(&format!("write_last_session failed: {e}"));
                }
            }
            Err(e) => {
                logging::log_error(&format!("current_terminal_session_id failed: {e}"));
            }
        }
    }
    if let Err(e) = session::last::prune_dead_last_sessions(sessions_dir) {
        logging::log_error(&format!("prune_dead_last_sessions failed: {e}"));
    }
}

#[cfg(not(unix))]
fn finalize_last_session(_sessions_dir: &Path, _session_id: &str, _session_deleted: bool) {
    logging::log_info("Skipping .last session tracking on non-Unix platform");
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

    let cli = Cli::parse();
    let mode = determine_mode(&cli)?;

    let mut app_config = config::load_config(cli.config.as_deref())?;
    config::apply_overrides(
        &mut app_config,
        cli.project.as_deref(),
        cli.region.as_deref(),
        cli.model.as_deref(),
    );
    config::validate(&app_config, cli.config.as_deref())?;

    let startup_session_id = resolve_startup_session_id(
        cli.session_id.as_deref(),
        cli.r#continue,
        &app_config.sessions_dir,
    )?;

    let factory = Arc::new(BackendFactory::new(app_config.clone()));
    let app_config_arc = Arc::new(app_config.clone());

    let startup_selection = factory
        .for_role(cli.role.as_deref().unwrap_or("default"))
        .await?;

    if cli.debug {
        logging::init_global(Some(create_log_path()?))?;
    }
    let mut logger: Option<Logger> = if cli.debug {
        Some(Logger::new(None)?)
    } else {
        None
    };

    if let Some(ref mut log) = logger {
        log.log_config(&app_config)?;
        log.flush()?;
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let merged_mcp_servers = mcp::config::merge_mcp_servers(&app_config.mcp_servers, &cwd);
    let mut valid_mcp_servers = BTreeMap::new();
    for (name, cfg) in merged_mcp_servers {
        let single = BTreeMap::from([(name.clone(), cfg.clone())]);
        match mcp::config::validate_mcp_servers(&single) {
            Ok(()) => {
                valid_mcp_servers.insert(name, cfg);
            }
            Err(e) => {
                logging::log_warn(&format!("Skipping invalid MCP server '{name}': {e}"));
            }
        }
    }
    let mcp_manager = if valid_mcp_servers.is_empty() {
        None
    } else {
        Some(Arc::new(
            mcp::McpManager::connect_all(&valid_mcp_servers).await,
        ))
    };
    let extra_tools_factory: Arc<dyn Fn() -> Vec<Box<dyn tools::Tool>> + Send + Sync> = {
        let mgr = mcp_manager.clone();
        Arc::new(move || mgr.as_ref().map_or_else(Vec::new, |m| m.tools()))
    };

    let skills = discover_skills_from_env();

    let session = Session::new(startup_session_id, app_config.sessions_dir.clone()).await?;
    let session_arc = Arc::new(tokio::sync::Mutex::new(session));

    let chat_mode = crate::types::ChatMode::new(cli.chat);

    let path_locks = Arc::new(PathLocks::new());

    let mut registry = build_tool_registry(
        Arc::clone(&session_arc),
        &app_config.tools,
        &skills,
        None,
        chat_mode.clone(),
        Arc::clone(&path_locks),
        extra_tools_factory(),
    )?;

    let spawner = build_agent_spawner_and_register(
        &mut registry,
        &factory,
        &app_config_arc,
        &skills,
        chat_mode.clone(),
        path_locks,
        extra_tools_factory,
    )?;

    let agent = Arc::new(
        spawn_agent(
            startup_selection,
            &app_config.tools,
            &app_config.retry,
            session_arc,
            registry,
        )
        .await?
        .with_compaction_config(&app_config.compaction)
        .with_retry_config(&app_config.retry)
        .with_thinking(app_config.thinking.clone())
        // This ordering is because both `with_skills` and `with_context_files` PREPEND to history.
        // because initial history is set from the input session
        .with_skills(&skills)
        .with_context_files()?
        .with_compaction_spawner(spawner)
        .with_chat_mode(chat_mode),
    );

    let frontend_result = match mode {
        Mode::SingleShot {
            prompt,
            json_schema,
            max_schema_retries,
        } => {
            // Inject schema instruction before logging so the log reflects what is actually sent.
            let effective_prompt = if let Some(ref schema) = json_schema {
                format!(
                    "{}\n\nYou MUST output ONLY valid JSON conforming to this schema (no markdown, no explanation):\n{}",
                    prompt, schema.raw
                )
            } else {
                prompt
            };
            if let Some(ref mut log) = logger {
                log.log_user_input(&effective_prompt)?;
            }
            frontend::stdout::run(
                agent.clone(),
                effective_prompt,
                cli.output_format,
                json_schema,
                max_schema_retries,
                logger.as_mut(),
            )
            .await
        }
        Mode::Repl { initial_prompt } => {
            frontend::tui::run(
                agent.clone(),
                initial_prompt,
                logger,
                &app_config,
                factory.clone(),
            )
            .await
        }
    };

    if let Some(ref mgr) = mcp_manager {
        mgr.shutdown().await;
    }

    if let Err(e) = agent.checkpoint_session().await {
        logging::log_error(&format!("checkpoint_session failed: {e}"));
    }

    let session_deleted = match agent.cleanup_empty_session().await {
        Ok(deleted) => deleted,
        Err(e) => {
            if cli.debug {
                logging::log_error(&format!("cleanup_empty_session failed: {e}"));
            }
            false
        }
    };

    let active_session_id = agent.session_id().await;
    finalize_last_session(
        &app_config.sessions_dir,
        &active_session_id,
        session_deleted,
    );

    // Flush the debug log before printing the session-ID epilogue so no buffered
    // entries are lost (static OnceLock is never dropped by Rust).
    logging::flush();
    // Intentional stderr write: session ID epilogue is printed after TUI tears down, safe to write directly.
    writeln!(io::stderr(), "Session ID: {}", active_session_id)?;
    frontend_result
}

/// Registers `/tmp` (on Unix) and the platform temp directory as extra
/// sandbox roots so file tools (`edit_file`, `write_file`) can always
/// read/write temp space regardless of `sandbox_root`. Both are needed on
/// macOS, where `std::env::temp_dir()` follows `$TMPDIR` to a per-user
/// `/var/folders/...` directory rather than `/tmp`. `bash` already has
/// unrestricted `/tmp` access, so this grants no new privilege beyond what
/// the agent already has.
fn extend_sandbox_with_tmp(policy: SandboxPolicy) -> SandboxPolicy {
    let policy = policy.with_extra_root(&std::env::temp_dir());
    #[cfg(unix)]
    let policy = policy.with_extra_root(Path::new("/tmp"));
    policy
}

/// Build a `ToolRegistry` with the standard tool set.
///
/// `agent_tool` is `Some` for sub-agent registries (enabling recursive spawning)
/// and `None` for the parent registry, where `build_agent_spawner_and_register`
/// adds `AgentTool` after constructing the spawner.
fn build_tool_registry(
    session: Arc<tokio::sync::Mutex<Session>>,
    tools_config: &config::ToolsConfig,
    skills: &HashMap<String, PathBuf>,
    agent_tool: Option<AgentTool>,
    chat_mode: crate::types::ChatMode,
    path_locks: Arc<PathLocks>,
    extra_tools: Vec<Box<dyn tools::Tool>>,
) -> Result<ToolRegistry> {
    let sandbox_policy = SandboxPolicy::new(Path::new(&tools_config.sandbox_root));
    let sandbox_policy = extend_sandbox_with_tmp(sandbox_policy);
    let mut reg = ToolRegistry::new();
    reg.register(Box::new(BashTool::new(
        tools_config.bash_allowlist.clone(),
        tools_config.bash_denylist.clone(),
        PathBuf::from(&tools_config.sandbox_root),
        tools_config.confirmation.clone(),
        Box::new(|_| true),
        chat_mode.clone(),
    )))?;
    reg.register(Box::new(EditFile::new(
        sandbox_policy.clone(),
        Arc::clone(&path_locks),
    )))?;
    reg.register(Box::new(WriteFileTool::new(
        sandbox_policy.clone(),
        path_locks,
    )))?;
    reg.register(Box::new(SearchTool::new(PathBuf::from(
        &tools_config.sandbox_root,
    ))))?;
    reg.register(Box::new(SkillTool::new(skills)))?;
    reg.register(Box::new(CreateTaskTool::new(Arc::clone(&session))))?;
    reg.register(Box::new(ListTasksTool::new(Arc::clone(&session))))?;
    reg.register(Box::new(UpdateTaskTool::new(Arc::clone(&session))))?;
    reg.register(Box::new(DeleteTaskTool::new(session)))?;
    reg.register(Box::new(ImageViewer::new(sandbox_policy)))?;
    if let Some(tool) = agent_tool {
        reg.register(Box::new(tool))?;
    }
    for tool in extra_tools {
        match reg.register(tool) {
            Ok(()) => {}
            Err(tools::ToolError::AlreadyRegistered { tool_name }) => {
                logging::log_warn(&format!(
                    "Skipping duplicate extra tool '{tool_name}': already registered"
                ));
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(reg)
}

/// Construct the `AgentSpawner` and register `AgentTool` into `registry`.
///
/// Uses a `OnceLock` to break the circular reference between the spawner and
/// the `registry_builder` closure that references it, enabling sub-agents to
/// spawn further sub-agents.
fn build_agent_spawner_and_register(
    registry: &mut ToolRegistry,
    factory: &Arc<BackendFactory>,
    app_config: &Arc<config::AppConfig>,
    skills: &HashMap<String, PathBuf>,
    chat_mode: crate::types::ChatMode,
    path_locks: Arc<PathLocks>,
    extra_tools_factory: Arc<dyn Fn() -> Vec<Box<dyn tools::Tool>> + Send + Sync>,
) -> Result<Arc<agent::AgentSpawner>> {
    let factory_clone = Arc::clone(factory);
    let app_config_clone = Arc::clone(app_config);
    let skills_clone = skills.clone();
    let tools_config = app_config.tools.clone();
    let available_roles: Vec<String> = app_config.models.keys().cloned().collect();

    let spawner_cell: Arc<std::sync::OnceLock<Arc<agent::AgentSpawner>>> =
        Arc::new(std::sync::OnceLock::new());
    let spawner_cell_clone = Arc::clone(&spawner_cell);
    let roles_for_closure = available_roles.clone();

    let spawner = Arc::new(agent::AgentSpawner {
        factory: factory_clone,
        app_config: app_config_clone,
        registry_builder: Box::new({
            let chat_mode_clone = chat_mode.clone();
            move |sub_session| {
                let agent_tool = spawner_cell_clone
                    .get()
                    .map(|s| AgentTool::new(Arc::clone(s), roles_for_closure.clone()));
                build_tool_registry(
                    sub_session,
                    &tools_config,
                    &skills_clone,
                    agent_tool,
                    chat_mode_clone.clone(),
                    Arc::clone(&path_locks),
                    extra_tools_factory(),
                )
            }
        }),
        parent_confirmation: app_config.tools.confirmation.clone(),
        skills: skills.clone(),
        chat_mode,
    });

    spawner_cell
        .set(Arc::clone(&spawner))
        .ok()
        .expect("spawner_cell set exactly once at startup");

    registry.register(Box::new(AgentTool::new(
        Arc::clone(&spawner),
        available_roles,
    )))?;
    Ok(spawner)
}

fn create_log_path() -> Result<PathBuf> {
    let duration = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .expect("Time went backwards");
    let timestamp = duration.as_millis();
    Ok(PathBuf::from(format!(
        "illustrious-manager_{}.log",
        timestamp
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Regression: on macOS, std::env::temp_dir() follows $TMPDIR to
    // /var/folders/.../T/, so registering only temp_dir() left /tmp outside
    // the sandbox and writes to /tmp/... were rejected.
    #[cfg(unix)]
    #[test]
    fn extend_sandbox_with_tmp_allows_write_paths_under_slash_tmp() {
        let sandbox_dir = tempfile::TempDir::new().expect("Failed to create sandbox dir");
        let policy = extend_sandbox_with_tmp(SandboxPolicy::new(sandbox_dir.path()));

        let target = Path::new("/tmp/illustrious-manager-tmp-root-regression-test.txt");
        let result = policy.validate_write_path(target);
        assert!(
            result.is_ok(),
            "Write path under /tmp must validate even when $TMPDIR points elsewhere: {:?}",
            result
        );
    }

    #[cfg(unix)]
    #[test]
    fn extend_sandbox_with_tmp_allows_platform_temp_dir() {
        let sandbox_dir = tempfile::TempDir::new().expect("Failed to create sandbox dir");
        let policy = extend_sandbox_with_tmp(SandboxPolicy::new(sandbox_dir.path()));

        let target = std::env::temp_dir().join("illustrious-manager-tempdir-regression-test.txt");
        let result = policy.validate_write_path(&target);
        assert!(
            result.is_ok(),
            "Write path under the platform temp dir must validate: {:?}",
            result
        );
    }

    #[test]
    fn single_shot_without_prompt_errors() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--single-shot"]).unwrap();
        let err = determine_mode(&cli).unwrap_err().to_string();
        assert!(
            err.contains("--single-shot"),
            "Error should mention --single-shot"
        );
    }

    #[test]
    fn single_shot_with_prompt_gives_single_shot_mode() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--single-shot", "hello"]).unwrap();
        match determine_mode(&cli).unwrap() {
            Mode::SingleShot { prompt, .. } => assert_eq!(prompt, "hello"),
            Mode::Repl { .. } => panic!("Expected SingleShot mode"),
        }
    }

    #[test]
    fn no_args_gives_repl_mode_with_no_initial_prompt() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        match determine_mode(&cli).unwrap() {
            Mode::Repl { initial_prompt } => assert!(initial_prompt.is_none()),
            Mode::SingleShot { .. } => panic!("Expected Repl mode"),
        }
    }

    #[test]
    fn prompt_without_single_shot_gives_repl_mode_with_initial_prompt() {
        let cli = Cli::try_parse_from(["illustrious-manager", "hello world"]).unwrap();
        match determine_mode(&cli).unwrap() {
            Mode::Repl { initial_prompt } => {
                assert_eq!(initial_prompt.as_deref(), Some("hello world"))
            }
            Mode::SingleShot { .. } => panic!("Expected Repl mode"),
        }
    }

    #[test]
    fn debug_flag_is_parsed_when_present() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--debug"]).unwrap();
        assert!(cli.debug);
    }

    #[test]
    fn debug_flag_is_false_when_not_present() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        assert!(!cli.debug);
    }

    #[test]
    fn session_id_flag_is_parsed() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--session-id",
            "01923456-7890-7abc-def0-123456789abc",
        ])
        .unwrap();
        assert_eq!(
            cli.session_id,
            Some("01923456-7890-7abc-def0-123456789abc".to_string())
        );
    }

    #[test]
    fn session_id_flag_defaults_to_none() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        assert!(cli.session_id.is_none());
    }

    #[test]
    fn output_format_defaults_to_text() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        assert_eq!(cli.output_format, frontend::stdout::OutputFormat::Text);
    }

    #[test]
    fn output_format_json_is_parsed() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--output-format",
            "json",
            "hello",
        ])
        .unwrap();
        assert_eq!(cli.output_format, frontend::stdout::OutputFormat::Json);
    }

    #[test]
    fn output_format_json_without_single_shot_errors() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--output-format", "json", "hello"])
            .unwrap();
        let err = determine_mode(&cli).unwrap_err().to_string();
        assert!(
            err.contains("--output-format"),
            "Error should mention --output-format"
        );
    }

    #[test]
    fn json_schema_is_none_when_not_provided() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--output-format",
            "json",
            "hello",
        ])
        .unwrap();
        assert!(cli.json_schema.is_none());
    }

    #[test]
    fn max_schema_retries_defaults_to_three() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        assert_eq!(cli.max_schema_retries, DEFAULT_MAX_SCHEMA_RETRIES);
    }

    #[test]
    fn max_schema_retries_is_overridden_when_provided() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--output-format",
            "json",
            "--max-schema-retries",
            "5",
            "hello",
        ])
        .unwrap();
        assert_eq!(cli.max_schema_retries, 5);
    }

    #[test]
    fn json_schema_without_single_shot_errors() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--json-schema",
            r#"{"type":"object"}"#,
            "hello",
        ])
        .unwrap();
        let err = determine_mode(&cli).unwrap_err().to_string();
        assert!(
            err.contains("--json-schema"),
            "error should mention --json-schema"
        );
    }

    #[test]
    fn json_schema_without_output_format_json_errors() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--json-schema",
            r#"{"type":"object"}"#,
            "hello",
        ])
        .unwrap();
        let err = determine_mode(&cli).unwrap_err().to_string();
        assert!(
            err.contains("--json-schema"),
            "error should mention --json-schema"
        );
    }

    #[test]
    fn json_schema_with_single_shot_and_json_format_succeeds() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--output-format",
            "json",
            "--json-schema",
            r#"{"type":"object"}"#,
            "hello",
        ])
        .unwrap();
        let mode = determine_mode(&cli).unwrap();
        match mode {
            Mode::SingleShot {
                prompt,
                json_schema,
                ..
            } => {
                assert_eq!(prompt, "hello");
                assert!(json_schema.is_some());
                assert_eq!(
                    json_schema.expect("some").raw.as_str(),
                    r#"{"type":"object"}"#
                );
            }
            Mode::Repl { .. } => panic!("Expected SingleShot mode"),
        }
    }

    #[test]
    fn json_schema_non_json_value_errors() {
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--output-format",
            "json",
            "--json-schema",
            "not valid json",
            "hello",
        ])
        .unwrap();
        let err = determine_mode(&cli).unwrap_err().to_string();
        assert!(
            err.contains("not valid JSON"),
            "error should describe invalid JSON"
        );
    }

    #[test]
    fn json_schema_invalid_schema_errors() {
        // Valid JSON but not a valid JSON Schema (unknown keyword that causes compilation failure).
        // Use a type value that jsonschema rejects.
        let cli = Cli::try_parse_from([
            "illustrious-manager",
            "--single-shot",
            "--output-format",
            "json",
            "--json-schema",
            r#"{"type": "notavalidtype"}"#,
            "hello",
        ])
        .unwrap();
        let err = determine_mode(&cli).unwrap_err().to_string();
        assert!(
            err.contains("compile"),
            "error should mention compilation failure"
        );
    }

    #[test]
    fn chat_flag_is_parsed_when_present() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--chat"]).unwrap();
        assert!(cli.chat);
    }

    #[test]
    fn chat_flag_defaults_to_false() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        assert!(!cli.chat);
    }

    #[test]
    fn role_flag_defaults_to_none() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).unwrap();
        assert!(cli.role.is_none());
    }

    #[test]
    fn role_flag_is_parsed() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--role", "fast"]).unwrap();
        assert_eq!(cli.role, Some("fast".to_string()));
    }

    #[test]
    fn role_flag_conflicts_with_model_flag() {
        let err = Cli::try_parse_from([
            "illustrious-manager",
            "--role",
            "fast",
            "--model",
            "claude-sonnet-4-20250514",
        ])
        .err()
        .expect("--role and --model must conflict");
        let err = err.to_string();
        assert!(
            err.contains("--role"),
            "conflict error should mention --role: {err}"
        );
        assert!(
            err.contains("--model"),
            "conflict error should mention --model: {err}"
        );
    }

    #[test]
    fn continue_flag_parses_and_defaults_to_false() {
        let cli = Cli::try_parse_from(["illustrious-manager"]).expect("parse default args");
        assert!(!cli.r#continue);

        let cli =
            Cli::try_parse_from(["illustrious-manager", "--continue"]).expect("parse --continue");
        assert!(cli.r#continue);
    }

    #[test]
    fn continue_flag_conflicts_with_session_id() {
        let err = Cli::try_parse_from([
            "illustrious-manager",
            "--continue",
            "--session-id",
            "01923456-7890-7abc-def0-123456789abc",
        ])
        .err()
        .expect("--continue and --session-id must conflict");
        let err = err.to_string();
        assert!(
            err.contains("--continue"),
            "conflict error should mention --continue: {err}"
        );
        assert!(
            err.contains("--session-id"),
            "conflict error should mention --session-id: {err}"
        );
    }

    #[test]
    fn continue_flag_allowed_with_single_shot() {
        let cli = Cli::try_parse_from(["illustrious-manager", "--continue", "--single-shot", "hi"])
            .expect("parse --continue --single-shot");
        assert!(cli.r#continue);
        match determine_mode(&cli).expect("determine_mode") {
            Mode::SingleShot { prompt, .. } => assert_eq!(prompt, "hi"),
            Mode::Repl { .. } => panic!("Expected SingleShot mode"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn finalize_last_session_skips_write_when_deleted_and_preserves_prior() {
        let dir = tempfile::TempDir::new().expect("temp dir");
        let sid = session::last::current_terminal_session_id().expect("unix sid");
        let prior = Session::new(None, dir.path().to_path_buf())
            .await
            .expect("prior session");
        session::last::write_last_session(dir.path(), sid, &prior.id).expect("write prior");

        let dead_path = dir.path().join(".last").join(u32::MAX.to_string());
        std::fs::write(&dead_path, "dead-session").expect("seed dead file");

        let deleted_id = uuid::Uuid::now_v7().to_string();
        finalize_last_session(dir.path(), &deleted_id, true);

        assert_eq!(
            session::last::resolve_last_session(dir.path(), sid).expect("resolve prior"),
            prior.id
        );
        assert!(!dead_path.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn finalize_last_session_writes_pointer_when_kept_and_prunes_dead() {
        let dir = tempfile::TempDir::new().expect("temp dir");
        let sid = session::last::current_terminal_session_id().expect("unix sid");
        let last_dir = dir.path().join(".last");
        std::fs::create_dir_all(&last_dir).expect("create .last dir");
        let dead_path = last_dir.join(u32::MAX.to_string());
        std::fs::write(&dead_path, "dead-session").expect("seed dead file");

        let session = Session::new(None, dir.path().to_path_buf())
            .await
            .expect("session");
        finalize_last_session(dir.path(), &session.id, false);

        assert_eq!(
            session::last::resolve_last_session(dir.path(), sid).expect("resolve active"),
            session.id
        );
        assert!(!dead_path.exists());
    }

    struct StubTool {
        name: String,
        description: String,
        is_write: bool,
        schema: serde_json::Value,
    }

    impl StubTool {
        fn new(name: &str, description: &str, is_write: bool) -> Self {
            Self {
                name: name.to_string(),
                description: description.to_string(),
                is_write,
                schema: serde_json::json!({ "type": "object" }),
            }
        }
    }

    #[async_trait::async_trait]
    impl tools::Tool for StubTool {
        fn name(&self) -> &str {
            &self.name
        }

        fn description(&self) -> &str {
            &self.description
        }

        fn input_schema(&self) -> &serde_json::Value {
            &self.schema
        }

        fn is_write_tool(&self) -> bool {
            self.is_write
        }

        async fn execute(
            &self,
            _input: serde_json::Value,
        ) -> std::result::Result<tools::ToolResult, tools::ToolError> {
            Ok(tools::ToolResult {
                content: vec![crate::types::ContentBlock::Text("ok".to_string())],
                is_error: false,
                agent_events: vec![],
            })
        }
    }

    #[tokio::test]
    async fn build_tool_registry_registers_extra_tools_and_skips_collisions() {
        let temp = tempfile::TempDir::new().expect("temp dir");
        let session = Arc::new(tokio::sync::Mutex::new(
            Session::new(None, temp.path().to_path_buf())
                .await
                .expect("session"),
        ));
        let tools_config = config::ToolsConfig {
            sandbox_root: temp.path().to_string_lossy().into_owned(),
            ..Default::default()
        };
        let skills = HashMap::new();
        let chat_mode = crate::types::ChatMode::new(false);
        let path_locks = Arc::new(PathLocks::new());

        let extra_tools: Vec<Box<dyn tools::Tool>> = vec![
            Box::new(StubTool::new("mcp__srv__alpha", "first alpha stub", false)),
            Box::new(StubTool::new("bash", "colliding bash stub", false)),
            Box::new(StubTool::new(
                "mcp__srv__alpha",
                "duplicate alpha stub",
                false,
            )),
        ];

        let registry = build_tool_registry(
            session,
            &tools_config,
            &skills,
            None,
            chat_mode,
            path_locks,
            extra_tools,
        )
        .expect("build_tool_registry should succeed on collision");

        let names = registry.tool_names();
        assert!(names.contains(&"bash".to_string()));
        assert!(names.contains(&"edit_file".to_string()));
        assert!(names.contains(&"write_file".to_string()));
        assert!(names.contains(&"search".to_string()));
        assert!(names.contains(&"skill".to_string()));
        assert!(names.contains(&"mcp__srv__alpha".to_string()));

        let bash_tool = registry.lookup("bash").expect("bash registered");
        assert_ne!(
            bash_tool.description(),
            "colliding bash stub",
            "built-in bash must not be overwritten by colliding extra tool"
        );

        let alpha_tool = registry
            .lookup("mcp__srv__alpha")
            .expect("mcp__srv__alpha registered");
        assert_eq!(
            alpha_tool.description(),
            "first alpha stub",
            "first extra tool must be retained on duplicate collision"
        );
    }

    #[tokio::test]
    async fn agent_spawner_registry_builder_wires_and_filters_extra_tools() {
        let temp = tempfile::TempDir::new().expect("temp dir");
        let sessions_dir = temp.path().join("sessions");
        let config_path = temp.path().join("config.toml");
        let config_toml = format!(
            "backend = \"vertex\"\nsessions_dir = {:?}\n\n[vertex]\nproject = \"test-project\"\nregion = \"us-east5\"\nmodel = \"claude-sonnet-4-20250514\"\n\n[tools]\nsandbox_root = {:?}\n",
            sessions_dir,
            temp.path()
        );
        std::fs::write(&config_path, config_toml).expect("write temp config");
        let app_config = config::load_config_from_path(&config_path).expect("load temp config");
        let app_config_arc = Arc::new(app_config);
        let factory = Arc::new(BackendFactory::new((*app_config_arc).clone()));
        let skills = HashMap::new();
        let chat_mode = crate::types::ChatMode::new(false);
        let path_locks = Arc::new(PathLocks::new());

        let extra_tools_factory: Arc<dyn Fn() -> Vec<Box<dyn tools::Tool>> + Send + Sync> =
            Arc::new(|| {
                vec![
                    Box::new(StubTool::new("mcp__srv__write_op", "write op", true)),
                    Box::new(StubTool::new("mcp__srv__read_op", "read op", false)),
                ]
            });

        let parent_session = Arc::new(tokio::sync::Mutex::new(
            Session::new(None, sessions_dir.clone())
                .await
                .expect("parent session"),
        ));
        let mut parent_registry = build_tool_registry(
            parent_session,
            &app_config_arc.tools,
            &skills,
            None,
            chat_mode.clone(),
            Arc::clone(&path_locks),
            extra_tools_factory(),
        )
        .expect("parent registry");

        let spawner = build_agent_spawner_and_register(
            &mut parent_registry,
            &factory,
            &app_config_arc,
            &skills,
            chat_mode,
            path_locks,
            extra_tools_factory,
        )
        .expect("build_agent_spawner_and_register");

        let sub_session = Arc::new(tokio::sync::Mutex::new(
            Session::new(None, sessions_dir).await.expect("sub session"),
        ));

        let default_reg = (spawner.registry_builder)(Arc::clone(&sub_session))
            .expect("sub-agent default registry");
        let default_names = default_reg.tool_names();
        assert!(default_names.contains(&"mcp__srv__write_op".to_string()));
        assert!(default_names.contains(&"mcp__srv__read_op".to_string()));
        assert!(default_names.contains(&"bash".to_string()));
        assert!(default_names.contains(&"agent".to_string()));

        let filtered_reg = (spawner.registry_builder)(Arc::clone(&sub_session))
            .expect("sub-agent registry for filter")
            .into_filtered(&["mcp__srv__write_op".to_string()]);
        assert_eq!(
            filtered_reg.tool_names(),
            vec!["mcp__srv__write_op".to_string()]
        );

        let chat_reg = (spawner.registry_builder)(sub_session)
            .expect("sub-agent registry for chat")
            .into_chat_compatible();
        let chat_names = chat_reg.tool_names();
        assert!(
            !chat_names.contains(&"mcp__srv__write_op".to_string()),
            "write extra tool must be excluded in chat mode"
        );
        assert!(
            chat_names.contains(&"mcp__srv__read_op".to_string()),
            "read-only extra tool must remain in chat mode"
        );
    }
}
