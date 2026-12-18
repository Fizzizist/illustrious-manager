use anyhow::Result;
use crossterm::event::{
    DisableBracketedPaste, EnableBracketedPaste, Event, EventStream, KeyCode, KeyEvent,
    KeyModifiers,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures::StreamExt;
use futures::channel::mpsc as fmpsc;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use std::io;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::commands::{CommandContext, DispatchResult, default_registry};
use super::completion::{Completer, CompletionResult, CompletionWorker};
use super::conversation_area::{ConversationArea, ConversationEntry, ConversationRole};
use super::diff::{render_edit_file_diff, render_write_file};
use super::input_area::{AppMode, InputArea};
use super::session_picker::{SessionPicker, SessionPickerAction};
use super::status_line::{self, StatusLineInfo, TokenUsage};
use super::tasks_picker::{TasksPicker, TasksPickerAction};
use super::terminal_status::{BlockedKind, TerminalStatus, TerminalStatusReporter};
use crate::agent::Agent;
use crate::backend::BackendFactory;
use crate::config::AppConfig;
use crate::logging::Logger;
use crate::session::SessionRef;
use crate::tools::ToolRegistry;
use crate::types::{AgentEvent, ConfirmationResponse};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppState {
    Input,
    Streaming,
    ToolConfirmation {
        name: String,
        input: serde_json::Value,
        index: usize,
    },
    SessionPicker,
    TasksPicker,
    Compacting,
    RunningBash,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppFocus {
    Input,
    Conversation,
}

#[derive(Debug, PartialEq, Eq)]
pub enum KeyDisposition {
    Quit,
    Consumed,
    PassThrough,
}

enum IdleOutcome {
    None,
    Done,
    Error(Option<String>),
}

pub struct App {
    pub input: InputArea,
    pub conversation: Vec<ConversationEntry>,
    pub current_response: String,
    pub current_thinking: String,
    pub streaming_timestamp: String,
    pub state: AppState,
    pub confirmation_tx: Option<fmpsc::UnboundedSender<ConfirmationResponse>>,
    pub cancel_token: Option<CancellationToken>,
    pub scroll_offset: u16,
    pub viewport_height: u16,
    pub text_width: u16,
    pub session_picker: Option<SessionPicker>,
    pub pending_session_refs: Vec<SessionRef>,
    pub tasks_picker: Option<TasksPicker>,
    pub usage: TokenUsage,
    pub subagent_usage: TokenUsage,
    pub last_input_total: u32,
    pub model: String,
    pub git_branch: Option<String>,
    pub working_dir: std::path::PathBuf,
    pub chat_mode: crate::types::ChatMode,
    pub interrupt_requested: bool,
    pending_w: bool,
    pending_g: bool,
    pub compaction_task: Option<tokio::task::JoinHandle<()>>,
    pub activity_start: Option<std::time::Instant>,
    tools: std::sync::Arc<ToolRegistry>,
    focus: AppFocus,
    completion_generation: u64,
    completion_worker: Option<CompletionWorker>,
    terminal_outcome: IdleOutcome,
}

impl App {
    pub fn set_state(&mut self, state: AppState) {
        self.state = state;
        match &self.state {
            AppState::Input => {
                self.input.set_mode(AppMode::Editing);
                self.input.reset_to_insert();
            }
            AppState::Streaming => self.input.set_mode(AppMode::Streaming),
            AppState::ToolConfirmation { name, input, .. } => {
                self.input.set_mode(AppMode::ToolConfirmation {
                    name: name.clone(),
                    input: input.clone(),
                });
            }
            AppState::SessionPicker => self.input.set_mode(AppMode::SessionPicker),
            AppState::TasksPicker => self.input.set_mode(AppMode::TasksPicker),
            AppState::Compacting => self.input.set_mode(AppMode::Compacting),
            AppState::RunningBash => self.input.set_mode(AppMode::RunningBash),
        }
        if self.state != AppState::Input {
            self.clear_completion();
        }
        self.pending_g = false;
        self.pending_w = false;
        self.interrupt_requested = false;
        self.terminal_outcome = IdleOutcome::None;
        self.activity_start = match &self.state {
            AppState::Streaming | AppState::RunningBash | AppState::Compacting => {
                Some(std::time::Instant::now())
            }
            _ => None,
        };
    }

    pub fn completion_generation(&self) -> u64 {
        self.completion_generation
    }

    pub fn set_completion_worker(&mut self, worker: CompletionWorker) {
        self.completion_worker = Some(worker);
    }

    pub fn clear_completion(&mut self) {
        self.completion_generation = self.completion_generation.wrapping_add(1);
        self.input.set_suggestion(None);
    }

    pub fn refresh_completion(&mut self) {
        self.completion_generation = self.completion_generation.wrapping_add(1);
        if self.state != AppState::Input
            || self.focus != AppFocus::Input
            || self.input.vim_mode() != hjkl_form::VimMode::Insert
        {
            self.input.set_suggestion(None);
            return;
        }
        let dispatched = self.completion_worker.as_ref().is_some_and(|worker| {
            worker.request(
                self.completion_generation,
                self.input.text(),
                self.input.cursor(),
            )
        });
        if !dispatched {
            self.input.set_suggestion(None);
        }
    }

    pub fn apply_completion_result(&mut self, result: CompletionResult) {
        if result.generation != self.completion_generation
            || self.state != AppState::Input
            || self.focus != AppFocus::Input
            || self.input.vim_mode() != hjkl_form::VimMode::Insert
        {
            return;
        }
        self.input.set_suggestion(result.suggestion);
    }

    pub fn handle_input_key(&mut self, key: KeyEvent) {
        if self.input.input(key) {
            self.terminal_outcome = IdleOutcome::None;
            self.refresh_completion();
        }
    }

    pub fn handle_paste(&mut self, text: &str) {
        if matches!(self.state, AppState::Input) {
            self.input.insert_paste(text);
            self.refresh_completion();
            self.terminal_outcome = IdleOutcome::None;
        }
    }

    pub fn terminal_title(&self) -> String {
        if let Some(name) = self.working_dir.file_name() {
            let name = name.to_string_lossy();
            if !name.is_empty() {
                return format!("im · {name}");
            }
        }
        if self.working_dir.has_root() && self.working_dir.parent().is_none() {
            "im · /".to_string()
        } else {
            "im".to_string()
        }
    }

    pub fn terminal_status(&self) -> TerminalStatus {
        match &self.state {
            AppState::Input => match &self.terminal_outcome {
                IdleOutcome::None => TerminalStatus::Idle,
                IdleOutcome::Done => TerminalStatus::Done,
                IdleOutcome::Error(msg) => TerminalStatus::Error { msg: msg.clone() },
            },
            AppState::SessionPicker | AppState::TasksPicker => TerminalStatus::Idle,
            AppState::Streaming | AppState::Compacting | AppState::RunningBash => {
                TerminalStatus::Working
            }
            AppState::ToolConfirmation { name, .. } => TerminalStatus::Blocked {
                kind: BlockedKind::Permission,
                msg: Some(format!("Approve {name}")),
            },
        }
    }

    pub fn new(tools: std::sync::Arc<ToolRegistry>) -> Self {
        Self {
            input: InputArea::new(),
            conversation: Vec::new(),
            current_response: String::new(),
            current_thinking: String::new(),
            streaming_timestamp: String::new(),
            state: AppState::Input,
            confirmation_tx: None,
            cancel_token: None,
            scroll_offset: 0,
            viewport_height: 0,
            text_width: 0,
            session_picker: None,
            pending_session_refs: Vec::new(),
            tasks_picker: None,
            usage: TokenUsage::default(),
            subagent_usage: TokenUsage::default(),
            last_input_total: 0,
            model: String::new(),
            git_branch: None,
            working_dir: std::path::PathBuf::new(),
            chat_mode: crate::types::ChatMode::default(),
            interrupt_requested: false,
            pending_g: false,
            pending_w: false,
            compaction_task: None,
            activity_start: None,
            tools,
            focus: AppFocus::Input,
            completion_generation: 0,
            completion_worker: None,
            terminal_outcome: IdleOutcome::None,
        }
    }

    pub fn load_history(&mut self, messages: &[crate::types::Message]) {
        if !messages.is_empty() {
            let (input_tokens, output_tokens) = status_line::estimate_usage_from_messages(messages);
            self.usage = TokenUsage {
                input_tokens: input_tokens as u64,
                output_tokens: output_tokens as u64,
                is_estimated: true,
            };
            // Seed last_input_total so the next real Usage event subtracts
            // correctly against the estimated context size.
            self.last_input_total = input_tokens;
        }

        for message in messages {
            let role = match message.role {
                crate::types::Role::User => ConversationRole::User,
                crate::types::Role::Assistant => ConversationRole::Assistant,
            };
            let timestamp = crate::timestamp::format_timestamp(message.created_at);

            // Re-derive per-turn 1-based indices for tool entries within each message.
            let tool_block_count = message
                .content
                .iter()
                .filter(|b| {
                    matches!(
                        b,
                        crate::types::ContentBlock::ToolUse { .. }
                            | crate::types::ContentBlock::ToolResult { .. }
                    )
                })
                .count();
            let is_indexed = tool_block_count > 0;
            let mut tool_index: usize = 0;

            for block in &message.content {
                let entry = match block {
                    crate::types::ContentBlock::Text(text) => Some(ConversationEntry::new(
                        role.clone(),
                        text.clone(),
                        timestamp.clone(),
                    )),
                    crate::types::ContentBlock::ToolUse { name, input, .. } => {
                        tool_index += 1;
                        let idx = if is_indexed { Some(tool_index) } else { None };
                        Some(self.tool_use_entry_indexed(
                            name,
                            input,
                            self.text_width as usize,
                            idx,
                            &timestamp,
                        ))
                    }
                    crate::types::ContentBlock::ToolResult {
                        content, is_error, ..
                    } => {
                        tool_index += 1;
                        let entry_role = if *is_error {
                            ConversationRole::Error
                        } else {
                            ConversationRole::ToolResult
                        };
                        let display: String = content
                            .iter()
                            .filter_map(|b| match b {
                                crate::types::ContentBlock::Text(s) => Some(s.clone()),
                                crate::types::ContentBlock::Image { media_type, .. } => {
                                    Some(crate::types::ContentBlock::image_placeholder(media_type))
                                }
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        let entry = if is_indexed && entry_role == ConversationRole::ToolResult {
                            ConversationEntry::new_indexed(
                                entry_role,
                                display,
                                tool_index,
                                timestamp.clone(),
                            )
                        } else {
                            ConversationEntry::new(entry_role, display, timestamp.clone())
                        };
                        Some(entry)
                    }
                    crate::types::ContentBlock::Thinking { text, .. } => {
                        Some(ConversationEntry::new(
                            ConversationRole::Thinking,
                            text.clone(),
                            timestamp.clone(),
                        ))
                    }
                    crate::types::ContentBlock::RedactedThinking { .. } => {
                        Some(ConversationEntry::new(
                            ConversationRole::Thinking,
                            "[redacted thinking]".to_string(),
                            timestamp.clone(),
                        ))
                    }
                    crate::types::ContentBlock::Image { media_type, .. } => {
                        Some(ConversationEntry::new(
                            role.clone(),
                            crate::types::ContentBlock::image_placeholder(media_type),
                            timestamp.clone(),
                        ))
                    }
                };
                if let Some(e) = entry {
                    self.conversation.push(e);
                }
            }
        }
    }

    pub fn add_info_message(&mut self, message: String) {
        self.conversation.push(ConversationEntry::new(
            ConversationRole::Info,
            message,
            crate::timestamp::format_now_timestamp(),
        ));
    }

    pub fn input_text(&self) -> String {
        self.input.text()
    }

    pub fn set_input(&mut self, text: &str) {
        self.input.clear();
        if !text.is_empty() {
            self.input.set_text(text);
        }
    }

    pub fn scroll_up(&mut self, amount: u16) {
        let max = self.max_scroll();
        self.scroll_offset = self.scroll_offset.saturating_add(amount).min(max);
    }

    pub fn scroll_down(&mut self, amount: u16) {
        self.scroll_offset = self.scroll_offset.saturating_sub(amount);
    }

    fn half_page(&self) -> u16 {
        (self.viewport_height / 2).max(1)
    }

    fn tool_use_markdown(&self, name: &str, input: &serde_json::Value) -> String {
        match self.tools.lookup(name) {
            Ok(tool) => format!("**{}**\n{}", tool.name(), tool.markdown_input(input)),
            Err(_) => format!(
                "{}\n{}",
                name,
                serde_json::to_string(input).unwrap_or_else(|_| "{}".to_string())
            ),
        }
    }

    /// Build a `ConversationEntry` for a tool use event.
    ///
    /// For `edit_file` and `write_file`, a word-level diff renderer is used.
    /// All other tools fall back to the standard markdown rendering.
    ///
    /// `width` may be 0 if called before the first render (e.g. from
    /// `load_history`); 80 is used as a sensible default in that case.
    /// `index` is the per-turn 1-based tool call index, or `None` for unindexed entries.
    fn tool_use_entry_indexed(
        &self,
        name: &str,
        input: &serde_json::Value,
        width: usize,
        index: Option<usize>,
        timestamp: &str,
    ) -> ConversationEntry {
        let effective_width = if width == 0 { 80 } else { width };
        let content = self.tool_use_markdown(name, input);
        match name {
            "edit_file" => {
                if let Some(lines) = render_edit_file_diff(input, effective_width) {
                    return ConversationEntry::new_with_lines_indexed(
                        ConversationRole::ToolUse,
                        content,
                        lines,
                        index,
                        timestamp.to_string(),
                    );
                }
            }
            "write_file" => {
                if let Some(lines) = render_write_file(input, effective_width) {
                    return ConversationEntry::new_with_lines_indexed(
                        ConversationRole::ToolUse,
                        content,
                        lines,
                        index,
                        timestamp.to_string(),
                    );
                }
            }
            _ => {}
        }
        match index {
            Some(i) => ConversationEntry::new_indexed(
                ConversationRole::ToolUse,
                content,
                i,
                timestamp.to_string(),
            ),
            None => {
                ConversationEntry::new(ConversationRole::ToolUse, content, timestamp.to_string())
            }
        }
    }

    fn request_interrupt(&mut self) {
        // Cancelled streams keep delivering up to a full channel of queued
        // deltas; the flag makes the TUI drop them until Interrupted arrives.
        self.interrupt_requested = true;
        if let Some(token) = &self.cancel_token {
            token.cancel();
        }
    }

    pub fn application_command(&mut self, key: &KeyEvent) -> KeyDisposition {
        match key {
            KeyEvent {
                code: KeyCode::Char('c'),
                modifiers: KeyModifiers::CONTROL,
                ..
            } => KeyDisposition::Quit,
            KeyEvent {
                code: KeyCode::Esc, ..
            } => match self.state {
                AppState::Streaming | AppState::RunningBash => {
                    self.request_interrupt();
                    KeyDisposition::Consumed
                }
                AppState::ToolConfirmation { .. } => {
                    if let Some(tx) = &self.confirmation_tx {
                        let _ = tx.unbounded_send(ConfirmationResponse::Rejected);
                    }
                    self.request_interrupt();
                    KeyDisposition::Consumed
                }
                _ => KeyDisposition::PassThrough,
            },
            _ => KeyDisposition::PassThrough,
        }
    }

    pub fn focus_command(&mut self, key: &KeyEvent) -> KeyDisposition {
        if self.pending_w {
            let result = match key {
                KeyEvent {
                    code: KeyCode::Char('k'),
                    modifiers: KeyModifiers::NONE,
                    ..
                } => {
                    self.focus = AppFocus::Conversation;
                    self.clear_completion();
                    KeyDisposition::Consumed
                }
                KeyEvent {
                    code: KeyCode::Char('j'),
                    modifiers: KeyModifiers::NONE,
                    ..
                } => {
                    self.focus = AppFocus::Input;
                    self.refresh_completion();
                    KeyDisposition::Consumed
                }
                _ => KeyDisposition::Consumed,
            };
            self.pending_w = false;
            return result;
        }

        if let KeyEvent {
            code: KeyCode::Char('w'),
            modifiers: KeyModifiers::CONTROL,
            ..
        } = key
        {
            self.pending_w = true;
            return KeyDisposition::Consumed;
        }

        match self.focus {
            AppFocus::Conversation => match key {
                KeyEvent {
                    code: KeyCode::Char('u'),
                    modifiers: KeyModifiers::CONTROL,
                    ..
                } => {
                    let amount = self.half_page();
                    self.scroll_up(amount);
                    KeyDisposition::Consumed
                }
                KeyEvent {
                    code: KeyCode::Char('d'),
                    modifiers: KeyModifiers::CONTROL,
                    ..
                } => {
                    let amount = self.half_page();
                    self.scroll_down(amount);
                    KeyDisposition::Consumed
                }
                KeyEvent {
                    code: KeyCode::Char('g'),
                    modifiers: KeyModifiers::NONE,
                    ..
                } => {
                    if self.pending_g {
                        self.pending_g = false;
                        let max = self.max_scroll();
                        self.scroll_offset = max;
                    } else {
                        self.pending_g = true;
                    }
                    KeyDisposition::Consumed
                }
                KeyEvent {
                    code: KeyCode::Char('G'),
                    modifiers,
                    ..
                } if modifiers.contains(KeyModifiers::SHIFT) => {
                    self.scroll_offset = 0;
                    self.pending_g = false;
                    KeyDisposition::Consumed
                }
                _ => {
                    self.pending_g = false;
                    KeyDisposition::Consumed
                }
            },
            AppFocus::Input => KeyDisposition::PassThrough,
        }
    }

    pub fn reset_for_session_switch(&mut self) {
        self.usage = TokenUsage::default();
        self.subagent_usage = TokenUsage::default();
        self.last_input_total = 0;
        self.tasks_picker = None;
        self.session_picker = None;
        self.pending_session_refs.clear();
        self.pending_g = false;
        self.pending_w = false;
        self.activity_start = None;
        self.terminal_outcome = IdleOutcome::None;
    }
}

fn extract_last_thinking_line(thinking: &str) -> Option<&str> {
    thinking.lines().rev().find(|line| !line.trim().is_empty())
}

fn is_drop_on_interrupt(event: &AgentEvent) -> bool {
    matches!(
        event,
        AgentEvent::TokenReceived(_) | AgentEvent::ThinkingReceived(_)
    )
}

fn drain_pending_deltas(
    app: &App,
    pending: AgentEvent,
    rx: &mut mpsc::Receiver<AgentEvent>,
) -> Option<AgentEvent> {
    if !app.interrupt_requested {
        return Some(pending);
    }
    let mut pending = Some(pending);
    loop {
        let event = pending.take().or_else(|| rx.try_recv().ok())?;
        if !is_drop_on_interrupt(&event) {
            return Some(event);
        }
    }
}

fn finish_turn_reset(app: &mut App) {
    app.current_response.clear();
    app.current_thinking.clear();
    app.streaming_timestamp.clear();
    app.confirmation_tx = None;
    app.cancel_token = None;
    app.set_state(AppState::Input);
    app.scroll_offset = 0;
    app.git_branch = status_line::detect_git_branch();
}

impl App {
    fn max_scroll(&mut self) -> u16 {
        if self.text_width == 0 {
            return 0;
        }
        let thinking_preview = extract_last_thinking_line(&self.current_thinking);
        let mut conv_area = ConversationArea::new(
            &mut self.conversation,
            !self.current_thinking.is_empty(),
            thinking_preview,
            &self.current_response,
            0,
            self.viewport_height,
            &self.streaming_timestamp,
        );
        conv_area.max_scroll(self.text_width)
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new(std::sync::Arc::new(ToolRegistry::new()))
    }
}

/// Render the app to a frame. Includes scroll and cursor positioning.
pub fn render_app(app: &mut App, frame: &mut ratatui::Frame) {
    let input_height = app
        .input
        .height_for_width(frame.area().width, frame.area().height);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(input_height),
            Constraint::Length(1),
        ])
        .split(frame.area());

    let text_width = chunks[0].width.saturating_sub(2);
    app.text_width = text_width;
    let thinking_preview = extract_last_thinking_line(&app.current_thinking);
    let mut conv_area = ConversationArea::new(
        &mut app.conversation,
        !app.current_thinking.is_empty(),
        thinking_preview,
        &app.current_response,
        app.scroll_offset,
        chunks[0].height.saturating_sub(2),
        &app.streaming_timestamp,
    );
    conv_area.render(frame, chunks[0], text_width);

    let input_disabled = match app.focus {
        AppFocus::Input => false,
        AppFocus::Conversation => true,
    };
    app.input
        .render(frame, chunks[1], input_disabled, app.interrupt_requested);

    let info = StatusLineInfo {
        model: &app.model,
        git_branch: app.git_branch.as_deref(),
        working_dir: &app.working_dir,
        usage: &app.usage,
        subagent_usage: Some(&app.subagent_usage),
        chat_mode: app.chat_mode.is_on(),
    };
    status_line::render_status_line(&info, frame, chunks[2]);

    if let Some(ref mut picker) = app.session_picker {
        picker.render(frame, frame.area());
    }

    if let Some(ref mut picker) = app.tasks_picker {
        picker.render(frame, frame.area());
    }
}

pub fn handle_agent_event(
    app: &mut App,
    event: AgentEvent,
    logger: Option<&mut Logger>,
) -> Result<()> {
    if let Some(log) = logger {
        log.log_event(&event)?;
        log.flush()?;
    }
    if app.interrupt_requested && is_drop_on_interrupt(&event) {
        return Ok(());
    }
    match event {
        AgentEvent::TokenReceived(text) => {
            app.current_response.push_str(&text);
            app.scroll_offset = 0;
        }
        AgentEvent::ResponseComplete(full) => {
            if !app.current_thinking.is_empty() {
                app.conversation.push(ConversationEntry::new(
                    ConversationRole::Thinking,
                    std::mem::take(&mut app.current_thinking),
                    app.streaming_timestamp.clone(),
                ));
            }
            app.conversation.push(ConversationEntry::new(
                ConversationRole::Assistant,
                full,
                app.streaming_timestamp.clone(),
            ));
            finish_turn_reset(app);
            app.terminal_outcome = IdleOutcome::Done;
        }
        AgentEvent::Error(msg) => {
            app.conversation.push(ConversationEntry::new(
                ConversationRole::Error,
                msg.clone(),
                crate::timestamp::format_now_timestamp(),
            ));
            finish_turn_reset(app);
            app.terminal_outcome = IdleOutcome::Error(Some(msg));
        }
        AgentEvent::Retrying(msg) => {
            app.conversation.push(ConversationEntry::new(
                ConversationRole::Error,
                msg,
                crate::timestamp::format_now_timestamp(),
            ));
        }
        AgentEvent::ToolUseReceived {
            name, input, index, ..
        } => {
            if !app.current_response.is_empty() {
                app.conversation.push(ConversationEntry::new(
                    ConversationRole::Assistant,
                    std::mem::take(&mut app.current_response),
                    app.streaming_timestamp.clone(),
                ));
            }
            let width = app.text_width as usize;
            let ts = app.streaming_timestamp.clone();
            let entry = app.tool_use_entry_indexed(&name, &input, width, Some(index), &ts);
            app.conversation.push(entry);
            app.scroll_offset = 0;
        }
        AgentEvent::ToolResult {
            name,
            content,
            is_error,
            index,
        } => {
            let role = if is_error {
                ConversationRole::Error
            } else {
                ConversationRole::ToolResult
            };
            let display = match app.tools.lookup(&name) {
                Ok(tool) => {
                    let result = crate::tools::ToolResult {
                        content: vec![crate::types::ContentBlock::Text(content)],
                        is_error: false,
                        agent_events: vec![],
                    };
                    tool.markdown_output(&result)
                }
                Err(_) => content,
            };
            let entry = if role == ConversationRole::ToolResult {
                ConversationEntry::new_indexed(
                    role,
                    display,
                    index,
                    app.streaming_timestamp.clone(),
                )
            } else {
                ConversationEntry::new(role, display, app.streaming_timestamp.clone())
            };
            app.conversation.push(entry);
            app.scroll_offset = 0;
        }
        AgentEvent::ToolConfirmationRequired {
            name, input, index, ..
        } => {
            if !app.current_response.is_empty() {
                app.conversation.push(ConversationEntry::new(
                    ConversationRole::Assistant,
                    std::mem::take(&mut app.current_response),
                    app.streaming_timestamp.clone(),
                ));
            }
            app.set_state(AppState::ToolConfirmation { name, input, index });
        }
        AgentEvent::Usage {
            input_tokens,
            output_tokens,
            ..
        } => {
            let new_input = input_tokens.saturating_sub(app.last_input_total);
            app.last_input_total = input_tokens;
            app.usage.add(new_input, output_tokens);
        }
        AgentEvent::SubAgentUsage {
            input_tokens,
            output_tokens,
            ..
        } => {
            app.subagent_usage.add(input_tokens, output_tokens);
        }
        AgentEvent::Interrupted { partial_text } => {
            if !partial_text.is_empty() {
                app.conversation.push(ConversationEntry::new(
                    ConversationRole::Assistant,
                    format!("{partial_text}\n*(interrupted)*"),
                    app.streaming_timestamp.clone(),
                ));
            } else {
                app.conversation.push(ConversationEntry::new(
                    ConversationRole::Info,
                    "*(interrupted)*".to_string(),
                    crate::timestamp::format_now_timestamp(),
                ));
            }
            app.current_response.clear();
            app.current_thinking.clear();
            app.confirmation_tx = None;
            app.cancel_token = None;
            app.set_state(AppState::Input);
            app.scroll_offset = 0;
        }
        AgentEvent::Warn(_) => {
            // Diagnostic only — written to the debug log via log_event; not shown in UI.
        }
        AgentEvent::ThinkingReceived(text) => {
            app.current_thinking.push_str(&text);
        }
        // AutoCompactTriggered is handled in run_app where we have access to the Agent
        // to call compact(). It must not reach this match arm.
        AgentEvent::AutoCompactTriggered { .. } => {}
        // CompactionComplete is handled in run_app where we have access to the Agent.
        // It must not reach this match arm.
        AgentEvent::CompactionComplete { .. } => {}
        AgentEvent::BashCommandComplete { is_error } => {
            if matches!(app.state, AppState::RunningBash) {
                let was_interrupted = app.interrupt_requested;
                app.cancel_token = None;
                app.set_state(AppState::Input);
                app.scroll_offset = 0;
                if !was_interrupted {
                    app.terminal_outcome = if is_error {
                        IdleOutcome::Error(None)
                    } else {
                        IdleOutcome::Done
                    };
                }
            }
        }
    }
    Ok(())
}

async fn handle_compaction_complete(app: &mut App, agent: &Agent, summary: &str, is_error: bool) {
    let outcome = if is_error {
        agent.reset_auto_compact_flag();
        app.conversation.push(ConversationEntry::new(
            ConversationRole::Error,
            summary.to_string(),
            crate::timestamp::format_now_timestamp(),
        ));
        IdleOutcome::Error(Some(summary.to_string()))
    } else {
        match agent.session_history().await {
            Ok(history) => {
                app.conversation.clear();
                app.current_response.clear();
                app.current_thinking.clear();
                app.scroll_offset = 0;
                app.reset_for_session_switch();
                app.load_history(&history);
                IdleOutcome::Done
            }
            Err(e) => {
                let msg = format!("Failed to reload history after compaction: {e}");
                app.conversation.push(ConversationEntry::new(
                    ConversationRole::Error,
                    msg.clone(),
                    crate::timestamp::format_now_timestamp(),
                ));
                IdleOutcome::Error(Some(msg))
            }
        }
    };
    app.set_state(AppState::Input);
    app.scroll_offset = 0;
    app.compaction_task = None;
    app.terminal_outcome = outcome;
}

fn finalize_terminal_status<W: io::Write>(
    reporter: &mut TerminalStatusReporter,
    writer: &mut W,
    result: Result<()>,
) -> Result<()> {
    let clear_result = reporter.clear(writer);
    match result {
        Ok(()) => clear_result.map_err(Into::into),
        Err(err) => Err(err),
    }
}

/// Run the TUI REPL. If `initial_prompt` is provided, it's sent immediately.
pub async fn run(
    agent: Arc<Agent>,
    initial_prompt: Option<String>,
    logger: Option<Logger>,
    config: &AppConfig,
    backend_factory: Arc<BackendFactory>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableBracketedPaste)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut reporter = TerminalStatusReporter::from_env();

    let result = run_app(
        &mut terminal,
        &mut reporter,
        agent,
        initial_prompt,
        logger,
        config,
        backend_factory,
    )
    .await;

    let result = finalize_terminal_status(&mut reporter, terminal.backend_mut(), result);
    disable_raw_mode()?;
    execute!(
        terminal.backend_mut(),
        LeaveAlternateScreen,
        DisableBracketedPaste
    )?;
    terminal.show_cursor()?;

    result
}

async fn run_app(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    reporter: &mut TerminalStatusReporter,
    agent: Arc<Agent>,
    initial_prompt: Option<String>,
    mut logger: Option<Logger>,
    config: &AppConfig,
    backend_factory: Arc<BackendFactory>,
) -> Result<()> {
    let mut app = App::new(agent.tools());
    app.model = agent.model();
    app.chat_mode = agent.chat_mode().clone();
    app.git_branch = status_line::detect_git_branch();
    app.working_dir = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    // we load just the session history here to avoid printing the loaded context messages from
    // skills and CLAUDE.md
    app.load_history(&agent.session_history().await?);
    let (event_tx, mut event_rx) = mpsc::channel::<AgentEvent>(100);
    let mut stream_task: Option<JoinHandle<()>> = None;
    let cmd_registry = default_registry();
    let commands: Vec<String> = cmd_registry
        .command_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let completer = Completer::with_defaults(
        app.working_dir.clone(),
        dirs::home_dir(),
        commands,
        agent.skill_names().to_vec(),
    );
    let (completion_worker, mut completion_rx) = CompletionWorker::spawn(completer);
    app.set_completion_worker(completion_worker);

    if let Some(prompt) = initial_prompt {
        if let Some(ref mut log) = logger {
            log.log_user_input(&prompt)?;
        }
        app.set_input(&prompt);
        stream_task = Some(submit_message(&mut app, agent.clone(), &event_tx).await?);
    }

    let mut tick_interval = tokio::time::interval(std::time::Duration::from_secs(1));
    tick_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    let mut terminal_events = EventStream::new();

    loop {
        app.viewport_height = terminal.size()?.height.saturating_sub(5);
        let title = app.terminal_title();
        reporter.report(&app.terminal_status(), Some(&title), terminal.backend_mut())?;
        terminal.draw(|frame| render_app(&mut app, frame))?;
        tokio::select! {
            Some(agent_event) = event_rx.recv() => {
                let agent_event = match drain_pending_deltas(&app, agent_event, &mut event_rx) {
                    Some(event) => event,
                    None => continue,
                };
                if let AgentEvent::CompactionComplete { summary, is_error } = &agent_event {
                    handle_compaction_complete(&mut app, &agent, summary, *is_error).await;
                } else if let AgentEvent::AutoCompactTriggered { current_tokens, threshold } = &agent_event {
                    app.conversation.push(ConversationEntry::new(
                        ConversationRole::Info,
                        format!(
                            "Auto-compact triggered: context ({} tokens) exceeded threshold ({} tokens)",
                            current_tokens, threshold
                        ),
                        crate::timestamp::format_now_timestamp(),
                    ));
                    app.set_state(AppState::Compacting);
                    app.scroll_offset = 0;
                    let compact_agent = agent.clone();
                    let compact_tx = event_tx.clone();
                    let compact_task = tokio::spawn(async move {
                        let result = compact_agent.compact().await;
                        let event = match result {
                            Ok(summary) => AgentEvent::CompactionComplete { summary, is_error: false },
                            Err(err) => AgentEvent::CompactionComplete { summary: err, is_error: true },
                        };
                        let _ = compact_tx.send(event).await;
                    });
                    app.compaction_task = Some(compact_task);
                } else {
                    handle_agent_event(&mut app, agent_event, logger.as_mut())?;
                }
            }
            _ = tick_interval.tick() => {
                if let Some(start) = app.activity_start {
                    let elapsed = start.elapsed();
                    app.input.set_elapsed_title(elapsed);
                }
            }
            Some(result) = completion_rx.recv() => {
                app.apply_completion_result(result);
            }
            Some(Ok(terminal_event)) = terminal_events.next() => {
                if let Event::Paste(text) = &terminal_event {
                    app.handle_paste(text);
                } else if let Event::Key(key) = terminal_event {
                    match app.application_command(&key) {
                        KeyDisposition::Quit => break,
                        KeyDisposition::Consumed => {}
                        KeyDisposition::PassThrough => {
                            if let KeyDisposition::Consumed = app.focus_command(&key) {
                                continue;
                            }
                            match app.state {
                        AppState::Input => {
                            match key {
                                KeyEvent {
                                    code: KeyCode::Enter,
                                    modifiers: KeyModifiers::NONE,
                                    ..
                                } if app.input.is_normal() => {
                                    let text = app.input_text();
                                    if !text.trim().is_empty() {
                                        let mut ctx = CommandContext {
                                            app: &mut app,
                                            agent: agent.clone(),
                                            config,
                                            event_tx: &event_tx,
                                            backend_factory: backend_factory.clone(),
                                        };
                                        let dispatch = cmd_registry.dispatch(&text, &mut ctx).await?;
                                        if dispatch == DispatchResult::Passthrough {
                                            if let Some(ref mut log) = logger {
                                                log.log_user_input(&text)?;
                                            }
                                            stream_task = Some(
                                                submit_message(&mut app, agent.clone(), &event_tx)
                                                    .await?,
                                            );
                                        }
                                    }
                                }
                                _ => {
                                    app.handle_input_key(key);
                                }
                            }
                        },
                        AppState::SessionPicker => {
                            if let Some(ref mut picker) = app.session_picker {
                                let action = picker.handle_key(key);
                                match action {
                                    SessionPickerAction::Close => {
                                        app.session_picker = None;
                                        app.set_state(AppState::Input);
                                    }
                                    SessionPickerAction::Select(session_id) => {
                                        app.session_picker = None;
                                        app.set_state(AppState::Input);
                                        // Abort any in-progress compaction before switching sessions
                                        if let Some(handle) = app.compaction_task.take() {
                                            handle.abort();
                                        }
                                        // Checkpoint current session WAL before switching
                                        if let Err(e) = agent.checkpoint_session().await {
                                            app.conversation.push(ConversationEntry::new(
                                                ConversationRole::Error,
                                                format!("Failed to checkpoint session: {e}"),
                                                crate::timestamp::format_now_timestamp(),
                                            ));
                                        }
                                        // Clean up current session if empty
                                        if let Err(e) = agent.cleanup_empty_session().await {
                                            app.conversation.push(ConversationEntry::new(
                                                ConversationRole::Error,
                                                format!("Failed to clean up empty session: {e}"),
                                                crate::timestamp::format_now_timestamp(),
                                            ));
                                        }
                                        // Reload the selected session
                                        match crate::session::Session::new(
                                            Some(session_id.clone()),
                                            config.sessions_dir.clone(),
                                        )
                                        .await
                                        {
                                            Ok(session) => {
                                                match session.conversation().load_history().await {
                                                    Ok(history) => {
                                                        app.conversation.clear();
                                                        app.current_response.clear();
                                                        app.scroll_offset = 0;
                                                        app.reset_for_session_switch();
                                                        app.load_history(&history);
                                                        agent.load_session(session).await;
                                                    }
                                                    Err(e) => {
                                                        app.conversation.push(ConversationEntry::new(
                                                            ConversationRole::Error,
                                                            format!("Failed to load session history: {e}"),
                                                            crate::timestamp::format_now_timestamp(),
                                                        ));
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                app.conversation.push(ConversationEntry::new(
                                                    ConversationRole::Error,
                                                    format!("Failed to open session: {e}"),
                                                    crate::timestamp::format_now_timestamp(),
                                                ));
                                            }
                                        }
                                    }
                                    SessionPickerAction::LoadMore => {
                                        let page_size = crate::frontend::tui::commands::SESSION_PAGE_SIZE;
                                        let (page, has_more) = crate::session::hydrate_next_page(&mut app.pending_session_refs, page_size).await;
                                        if let Some(ref mut picker) = app.session_picker {
                                            picker.extend(page, has_more);
                                        }
                                    }
                                    SessionPickerAction::None => {}
                                }
                            }
                        },
                        AppState::TasksPicker => {
                            if let Some(ref mut picker) = app.tasks_picker {
                                let action = picker.handle_key(key);
                                if matches!(action, TasksPickerAction::Close) {
                                    app.tasks_picker = None;
                                    app.set_state(AppState::Input);
                                }
                            } else {
                                app.set_state(AppState::Input);
                            }
                        },
                        AppState::ToolConfirmation { .. } => {
                            let response = match key {
                                KeyEvent {
                                    code: KeyCode::Char('y') | KeyCode::Char('Y'),
                                    ..
                                } => Some(ConfirmationResponse::Approved),
                                KeyEvent {
                                    code: KeyCode::Char('n') | KeyCode::Char('N'),
                                    ..
                                } => Some(ConfirmationResponse::Rejected),
                                _ => None,
                            };
                            if let Some(response) = response {
                                let (name, input, index) = match &app.state {
                                    AppState::ToolConfirmation { name, input, index } => {
                                        (name.clone(), input.clone(), *index)
                                    }
                                    _ => unreachable!(),
                                };
                                let width = app.text_width as usize;
                                let entry = app.tool_use_entry_indexed(&name, &input, width, Some(index), &app.streaming_timestamp);
                                app.conversation.push(entry);
                                let sent = app
                                    .confirmation_tx
                                    .as_ref()
                                    .is_some_and(|tx| tx.unbounded_send(response).is_ok());
                                if sent {
                                    app.set_state(AppState::Streaming);
                                } else {
                                    app.conversation.push(ConversationEntry::new(
                                        ConversationRole::Error,
                                        "Confirmation channel closed unexpectedly.".to_string(),
                                        crate::timestamp::format_now_timestamp(),
                                    ));
                                    app.confirmation_tx = None;
                                    app.set_state(AppState::Input);
                                }
                            }
                        }
                        AppState::Compacting => {
                            if let KeyEvent { code: KeyCode::Esc, .. } = key {
                                if let Some(handle) = app.compaction_task.take() {
                                    handle.abort();
                                }
                                app.set_state(AppState::Input);
                                app.scroll_offset = 0;
                            }
                        },
                        _ => {}
                    }
                }
            }
        }
        }
        }
    }

    if let Some(handle) = stream_task {
        handle.abort();
    }

    if let Some(handle) = app.compaction_task {
        handle.abort();
    }

    Ok(())
}

pub async fn submit_message(
    app: &mut App,
    agent: Arc<Agent>,
    event_tx: &mpsc::Sender<AgentEvent>,
) -> Result<JoinHandle<()>> {
    let input = app.input_text();
    app.input.clear();

    app.conversation.push(ConversationEntry::new(
        ConversationRole::User,
        input.clone(),
        crate::timestamp::format_now_timestamp(),
    ));

    app.scroll_offset = 0;
    app.streaming_timestamp = crate::timestamp::format_now_timestamp();
    app.set_state(AppState::Streaming);

    let (confirm_tx, confirm_rx) = fmpsc::unbounded::<ConfirmationResponse>();
    app.confirmation_tx = Some(confirm_tx);

    let cancel_token = CancellationToken::new();
    app.cancel_token = Some(cancel_token.clone());

    let tx = event_tx.clone();

    let handle = tokio::spawn(async move {
        match agent
            .send(input, Some(confirm_rx), Some(cancel_token))
            .await
        {
            Ok(mut stream) => {
                while let Some(event) = stream.next().await {
                    if tx.send(event).await.is_err() {
                        break;
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(AgentEvent::Error(e.to_string())).await;
            }
        }
    });

    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scroll_offset_starts_at_zero() {
        let app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert_eq!(app.scroll_offset, 0);
    }

    fn app_with_content(viewport_height: u16) -> App {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.viewport_height = viewport_height;
        app.text_width = 58;
        for i in 0..40 {
            app.conversation.push(ConversationEntry::new(
                ConversationRole::User,
                format!("line {i}"),
                String::new(),
            ));
        }
        app
    }

    #[test]
    fn scroll_up_increases_offset() {
        let mut app = app_with_content(10);
        app.scroll_up(10);
        assert_eq!(app.scroll_offset, 10);
        app.scroll_up(5);
        assert_eq!(app.scroll_offset, 15);
    }

    #[test]
    fn max_scroll_returns_zero_when_text_width_not_set() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.viewport_height = 10;
        for i in 0..40 {
            app.conversation.push(ConversationEntry::new(
                ConversationRole::User,
                format!("line {i}"),
                String::new(),
            ));
        }
        assert_eq!(app.text_width, 0);
        assert_eq!(app.max_scroll(), 0);
    }

    #[test]
    fn scroll_up_clamps_at_max_scroll() {
        let mut app = app_with_content(10);
        let max = app.max_scroll();
        app.scroll_up(max + 50);
        assert_eq!(app.scroll_offset, max);
    }

    #[test]
    fn scroll_down_decreases_offset() {
        let mut app = app_with_content(10);
        app.scroll_offset = 20;
        app.scroll_down(10);
        assert_eq!(app.scroll_offset, 10);
    }

    #[test]
    fn scroll_down_does_not_underflow() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.scroll_offset = 5;
        app.scroll_down(20);
        assert_eq!(app.scroll_offset, 0);
    }

    #[tokio::test]
    async fn submit_message_resets_scroll_offset() {
        use crate::agent::Agent;
        use crate::backend::LlmBackend;
        use crate::types::*;
        use async_trait::async_trait;
        use std::sync::Arc;
        use tokio::sync::mpsc;

        struct StubBackend;

        #[async_trait]
        impl LlmBackend for StubBackend {
            async fn send_message(
                &self,
                _messages: &[Message],
                _config: &RequestConfig,
            ) -> anyhow::Result<BoxStream<anyhow::Result<StreamEvent>>> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let dir = tempfile::TempDir::new().expect("temp dir");
        let session = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::session::Session::new(None, dir.keep())
                .await
                .expect("test session"),
        ));
        let agent = Arc::new(
            Agent::new(
                Box::new(StubBackend),
                RequestConfig {
                    model: "test".to_string(),
                    max_tokens: 1024,
                    ..Default::default()
                },
                session,
            )
            .await,
        );

        let mut app = app_with_content(10);
        app.scroll_offset = 15;
        app.set_input("hello");

        let (tx, _rx) = mpsc::channel(10);
        submit_message(&mut app, agent, &tx)
            .await
            .expect("submit must succeed");

        assert_eq!(app.scroll_offset, 0);
    }

    #[test]
    fn handle_agent_event_logs_tool_use_to_logger() {
        use crate::logging::Logger;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().expect("temp dir");
        let log_path = temp_dir.path().join("test.log");
        let mut logger = Logger::new(Some(log_path.clone())).expect("logger");
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let event = AgentEvent::ToolUseReceived {
            id: "t1".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            index: 1,
        };

        handle_agent_event(&mut app, event, Some(&mut logger)).expect("handle event");
        drop(logger);

        let content = std::fs::read_to_string(&log_path).expect("read log");
        assert!(content.contains("[TOOL CALL]"), "should log tool call");
        assert!(content.contains("name: bash"), "should log tool name");
    }

    #[test]
    fn handle_agent_event_logs_response_complete_to_logger() {
        use crate::logging::Logger;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().expect("temp dir");
        let log_path = temp_dir.path().join("test.log");
        let mut logger = Logger::new(Some(log_path.clone())).expect("logger");
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let event = AgentEvent::ResponseComplete("hello world".to_string());

        handle_agent_event(&mut app, event, Some(&mut logger)).expect("handle event");
        drop(logger);

        let content = std::fs::read_to_string(&log_path).expect("read log");
        assert!(
            content.contains("[ASSISTANT RESPONSE]"),
            "should log response"
        );
        assert!(
            content.contains("hello world"),
            "should log response content"
        );
    }

    #[test]
    fn handle_agent_event_with_no_logger_does_not_panic() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let event = AgentEvent::ResponseComplete("test".to_string());
        handle_agent_event(&mut app, event, None).expect("should not error without logger");
    }

    #[test]
    fn response_complete_refreshes_git_branch() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.git_branch = Some("old-branch".to_string());
        let event = AgentEvent::ResponseComplete("done".to_string());
        handle_agent_event(&mut app, event, None).expect("handle event");
        let current = status_line::detect_git_branch();
        assert_eq!(
            app.git_branch, current,
            "ResponseComplete should refresh git branch"
        );
    }

    #[test]
    fn error_event_refreshes_git_branch() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.git_branch = Some("old-branch".to_string());
        let event = AgentEvent::Error("oops".to_string());
        handle_agent_event(&mut app, event, None).expect("handle event");
        let current = status_line::detect_git_branch();
        assert_eq!(app.git_branch, current, "Error should refresh git branch");
    }

    #[test]
    fn usage_event_accumulates_token_counts() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert_eq!(app.usage.input_tokens, 0);
        assert_eq!(app.usage.output_tokens, 0);

        // First turn: 100 input tokens reported (all new), 50 output
        let event = AgentEvent::Usage {
            input_tokens: 100,
            output_tokens: 50,
            stop_reason: "end_turn".to_string(),
        };
        handle_agent_event(&mut app, event, None).expect("handle usage event");

        assert_eq!(app.usage.input_tokens, 100);
        assert_eq!(app.usage.output_tokens, 50);
        assert_eq!(app.last_input_total, 100);

        // Second turn: API reports 300 total input tokens (prior 100 cached + 200 new), 75 output.
        // We should only count the 200 new tokens, not the full 300.
        let event2 = AgentEvent::Usage {
            input_tokens: 300,
            output_tokens: 75,
            stop_reason: "end_turn".to_string(),
        };
        handle_agent_event(&mut app, event2, None).expect("handle second usage event");

        assert_eq!(
            app.usage.input_tokens, 300,
            "100 first turn + 200 new = 300"
        );
        assert_eq!(app.usage.output_tokens, 125);
        assert_eq!(app.last_input_total, 300);
    }

    #[test]
    fn usage_event_does_not_double_count_cached_input_tokens() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        // Simulate 3 turns where the context grows by different amounts each time.
        // Turn 1: 500 total input (all new)
        handle_agent_event(
            &mut app,
            AgentEvent::Usage {
                input_tokens: 500,
                output_tokens: 100,
                stop_reason: "end_turn".to_string(),
            },
            None,
        )
        .expect("turn 1");

        // Turn 2: 700 total input (500 cached + 200 new)
        handle_agent_event(
            &mut app,
            AgentEvent::Usage {
                input_tokens: 700,
                output_tokens: 150,
                stop_reason: "end_turn".to_string(),
            },
            None,
        )
        .expect("turn 2");

        // Turn 3: 850 total input (700 cached + 150 new)
        handle_agent_event(
            &mut app,
            AgentEvent::Usage {
                input_tokens: 850,
                output_tokens: 80,
                stop_reason: "end_turn".to_string(),
            },
            None,
        )
        .expect("turn 3");

        // Unique input tokens: 500 + 200 + 150 = 850
        assert_eq!(
            app.usage.input_tokens, 850,
            "should count only unique input tokens across turns"
        );
        assert_eq!(app.usage.output_tokens, 330);
        assert_eq!(app.last_input_total, 850);
    }

    #[test]
    fn subagent_usage_event_feeds_subagent_usage_only() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert_eq!(app.subagent_usage.input_tokens, 0);
        assert_eq!(app.subagent_usage.output_tokens, 0);

        let event = AgentEvent::SubAgentUsage {
            input_tokens: 200,
            output_tokens: 80,
            role: "default".to_string(),
        };
        handle_agent_event(&mut app, event, None).expect("handle SubAgentUsage");

        // SubAgentUsage must NOT touch app.usage
        assert_eq!(app.usage.input_tokens, 0, "parent usage must stay zero");
        assert_eq!(app.usage.output_tokens, 0, "parent usage must stay zero");

        // SubAgentUsage MUST accumulate into app.subagent_usage
        assert_eq!(app.subagent_usage.input_tokens, 200);
        assert_eq!(app.subagent_usage.output_tokens, 80);
        assert_eq!(app.last_input_total, 0);

        // A subsequent SubAgentUsage should add on top.
        let event2 = AgentEvent::SubAgentUsage {
            input_tokens: 50,
            output_tokens: 30,
            role: "fast".to_string(),
        };
        handle_agent_event(&mut app, event2, None).expect("handle second SubAgentUsage");

        assert_eq!(app.subagent_usage.input_tokens, 250);
        assert_eq!(app.subagent_usage.output_tokens, 110);
        // parent still untouched
        assert_eq!(app.usage.input_tokens, 0);
    }

    #[test]
    fn parent_usage_event_does_not_touch_subagent_usage() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let event = AgentEvent::Usage {
            input_tokens: 100,
            output_tokens: 50,
            stop_reason: "end_turn".to_string(),
        };
        handle_agent_event(&mut app, event, None).expect("handle Usage");

        assert_eq!(app.usage.input_tokens, 100);
        assert_eq!(
            app.subagent_usage.input_tokens, 0,
            "subagent_usage must be untouched by Usage event"
        );
        assert_eq!(
            app.subagent_usage.output_tokens, 0,
            "subagent_usage must be untouched by Usage event"
        );
    }

    #[test]
    fn session_switch_resets_both_usage_counters() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        app.usage.add(500, 200);
        app.subagent_usage.add(300, 100);
        app.last_input_total = 500;

        app.reset_for_session_switch();

        assert_eq!(app.usage.input_tokens, 0, "usage should be reset");
        assert_eq!(app.usage.output_tokens, 0);
        assert_eq!(
            app.subagent_usage.input_tokens, 0,
            "subagent_usage should be reset"
        );
        assert_eq!(app.subagent_usage.output_tokens, 0);
        assert_eq!(app.last_input_total, 0);
    }

    #[test]
    fn session_switch_clears_tasks_picker_and_session_picker() {
        use crate::frontend::tui::TasksPicker;
        use crate::session::TaskRecord;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let task = TaskRecord {
            id: 1,
            title: "task".to_string(),
            description: None,
            status: crate::session::TaskStatus::Pending,
            created_at: 0,
            updated_at: 0,
        };
        app.tasks_picker = Some(TasksPicker::new(vec![task]));
        app.session_picker = Some(crate::frontend::tui::SessionPicker::new(vec![], false));

        app.reset_for_session_switch();

        assert!(
            app.tasks_picker.is_none(),
            "tasks_picker should be cleared on session switch"
        );
        assert!(
            app.session_picker.is_none(),
            "session_picker should be cleared on session switch"
        );
    }

    #[test]
    fn tasks_picker_close_transitions_back_to_input() {
        use crate::frontend::tui::TasksPicker;
        use crate::frontend::tui::tasks_picker::TasksPickerAction;
        use crate::session::TaskRecord;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let task = TaskRecord {
            id: 1,
            title: "a task".to_string(),
            description: None,
            status: crate::session::TaskStatus::Pending,
            created_at: 0,
            updated_at: 0,
        };
        app.tasks_picker = Some(TasksPicker::new(vec![task]));
        app.set_state(AppState::TasksPicker);

        let picker = app.tasks_picker.as_mut().expect("picker");
        let action = picker.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Char('q'),
            crossterm::event::KeyModifiers::NONE,
        ));
        assert_eq!(action, TasksPickerAction::Close);

        if matches!(action, TasksPickerAction::Close) {
            app.tasks_picker = None;
            app.set_state(AppState::Input);
        }

        assert_eq!(app.state, AppState::Input);
        assert!(app.tasks_picker.is_none());
    }

    #[test]
    fn tasks_picker_esc_also_closes() {
        use crate::frontend::tui::TasksPicker;
        use crate::frontend::tui::tasks_picker::TasksPickerAction;
        use crate::session::TaskRecord;

        let task = TaskRecord {
            id: 1,
            title: "a task".to_string(),
            description: None,
            status: crate::session::TaskStatus::Pending,
            created_at: 0,
            updated_at: 0,
        };
        let mut picker = TasksPicker::new(vec![task]);
        let action = picker.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Esc,
            crossterm::event::KeyModifiers::NONE,
        ));
        assert_eq!(action, TasksPickerAction::Close);
    }

    #[test]
    fn render_app_includes_status_line() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.model = "test-model".to_string();
        app.usage.add(1000, 500);
        app.git_branch = Some("main".to_string());
        app.working_dir = std::path::PathBuf::from("/test/project");

        let backend = ratatui::backend::TestBackend::new(80, 20);
        let mut terminal = ratatui::Terminal::new(backend).expect("terminal creation");
        terminal
            .draw(|frame| {
                render_app(&mut app, frame);
            })
            .expect("draw");

        let rendered = format!("{:?}", terminal.backend());
        assert!(
            rendered.contains("test-model"),
            "status line should show model name"
        );
        assert!(
            rendered.contains("main"),
            "status line should show git branch"
        );
        assert!(
            rendered.contains("↑1.0k"),
            "status line should show input tokens"
        );
        assert!(
            rendered.contains("↓500"),
            "status line should show output tokens"
        );
    }

    #[test]
    fn render_app_with_subagent_usage_shows_arrow_glyph() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.model = "test-model".to_string();
        app.usage.add(1000, 500);
        app.subagent_usage.add(300, 100);
        app.git_branch = Some("main".to_string());
        app.working_dir = std::path::PathBuf::from("/test/project");

        let backend = ratatui::backend::TestBackend::new(120, 20);
        let mut terminal = ratatui::Terminal::new(backend).expect("terminal creation");
        terminal
            .draw(|frame| {
                render_app(&mut app, frame);
            })
            .expect("draw");

        let rendered = format!("{:?}", terminal.backend());
        assert!(
            rendered.contains('↗'),
            "status line should show ↗ glyph when subagent_usage is non-zero"
        );
        assert!(
            rendered.contains("↑300"),
            "status line should show subagent input tokens"
        );
    }

    #[test]
    fn render_app_with_tasks_picker_overlay_snapshot() {
        use crate::frontend::tui::TasksPicker;
        use crate::session::{TaskRecord, TaskStatus};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.model = "test-model".to_string();
        app.working_dir = std::path::PathBuf::from("/test/project");

        let tasks = vec![
            TaskRecord {
                id: 1,
                title: "implement feature".to_string(),
                description: None,
                status: TaskStatus::InProgress,
                created_at: 1000,
                updated_at: 1000,
            },
            TaskRecord {
                id: 2,
                title: "write tests".to_string(),
                description: None,
                status: TaskStatus::Pending,
                created_at: 2000,
                updated_at: 2000,
            },
        ];
        app.tasks_picker = Some(TasksPicker::new(tasks));
        app.set_state(AppState::TasksPicker);

        let backend = ratatui::backend::TestBackend::new(80, 24);
        let mut terminal = ratatui::Terminal::new(backend).expect("terminal creation");
        terminal
            .draw(|frame| {
                render_app(&mut app, frame);
            })
            .expect("draw");

        insta::assert_snapshot!("render_app_with_tasks_picker_overlay", terminal.backend());
    }

    #[test]
    fn tool_use_received_preserves_accumulated_text_as_assistant_entry() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.current_response = "Let me look into that.".to_string();

        let event = AgentEvent::ToolUseReceived {
            id: "t1".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            index: 1,
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        let assistant_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::Assistant)
            .collect();
        assert_eq!(
            assistant_entries.len(),
            1,
            "should have saved assistant text"
        );
        assert_eq!(
            assistant_entries[0].content, "Let me look into that.",
            "saved text should match streamed text"
        );
        assert!(
            app.current_response.is_empty(),
            "current_response should be cleared after saving"
        );

        let tool_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::ToolUse)
            .collect();
        assert_eq!(tool_entries.len(), 1, "should also have the tool use entry");
    }

    #[test]
    fn tool_use_received_with_no_accumulated_text_does_not_add_empty_assistant() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let event = AgentEvent::ToolUseReceived {
            id: "t1".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            index: 1,
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        let assistant_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::Assistant)
            .collect();
        assert!(
            assistant_entries.is_empty(),
            "should not add empty assistant entry"
        );
    }

    #[test]
    fn tool_confirmation_required_preserves_accumulated_text_as_assistant_entry() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.current_response = "I need to edit the file.".to_string();

        let event = AgentEvent::ToolConfirmationRequired {
            id: "t1".to_string(),
            name: "edit_file".to_string(),
            input: serde_json::json!({"path": "/tmp/test.txt"}),
            index: 1,
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        let assistant_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::Assistant)
            .collect();
        assert_eq!(
            assistant_entries.len(),
            1,
            "should have saved assistant text"
        );
        assert_eq!(
            assistant_entries[0].content, "I need to edit the file.",
            "saved text should match streamed text"
        );
        assert!(
            app.current_response.is_empty(),
            "current_response should be cleared after saving"
        );
    }

    #[test]
    fn load_history_populates_conversation_from_messages() {
        use crate::types::{Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let messages = vec![
            Message::text(Role::User, "hello".to_string()),
            Message::text(Role::Assistant, "hi there".to_string()),
            Message::text(Role::User, "how are you?".to_string()),
            Message::text(Role::Assistant, "doing well".to_string()),
        ];

        app.load_history(&messages);

        assert_eq!(app.conversation.len(), 4);
        assert_eq!(app.conversation[0].role, ConversationRole::User);
        assert_eq!(app.conversation[0].content, "hello");
        assert_eq!(app.conversation[1].role, ConversationRole::Assistant);
        assert_eq!(app.conversation[1].content, "hi there");
        assert_eq!(app.conversation[2].role, ConversationRole::User);
        assert_eq!(app.conversation[2].content, "how are you?");
        assert_eq!(app.conversation[3].role, ConversationRole::Assistant);
        assert_eq!(app.conversation[3].content, "doing well");
    }

    #[test]
    fn load_history_with_tool_use_and_result_blocks() {
        use crate::types::{ContentBlock, Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let messages = vec![
            Message::text(Role::User, "run ls".to_string()),
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Text("let me check".to_string()),
                    ContentBlock::ToolUse {
                        id: "t1".to_string(),
                        name: "bash".to_string(),
                        input: serde_json::json!({"command": "ls"}),
                        signature: None,
                    },
                ],
                created_at: 0.0,
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".to_string(),
                    content: vec![ContentBlock::Text("file.txt".to_string())],
                    is_error: false,
                }],
                created_at: 0.0,
            },
            Message::text(Role::Assistant, "here is the file".to_string()),
        ];

        app.load_history(&messages);

        assert_eq!(app.conversation.len(), 5);
        assert_eq!(app.conversation[0].role, ConversationRole::User);
        assert_eq!(app.conversation[0].content, "run ls");
        assert_eq!(app.conversation[1].role, ConversationRole::Assistant);
        assert_eq!(app.conversation[1].content, "let me check");
        assert_eq!(app.conversation[2].role, ConversationRole::ToolUse);
        assert!(app.conversation[2].content.contains("bash"));
        assert_eq!(app.conversation[3].role, ConversationRole::ToolResult);
        assert_eq!(app.conversation[3].content, "file.txt");
        assert_eq!(app.conversation[4].role, ConversationRole::Assistant);
        assert_eq!(app.conversation[4].content, "here is the file");
    }

    #[test]
    fn load_history_renders_cancelled_tool_pair_as_tool_use_and_error() {
        use crate::types::{ContentBlock, Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let messages = vec![
            Message::text(Role::User, "run the thing".to_string()),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "s1".to_string(),
                    name: "bash".to_string(),
                    input: serde_json::json!({"command": "sleep"}),
                    signature: None,
                }],
                created_at: 0.0,
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "s1".to_string(),
                    content: vec![ContentBlock::Text("Tool cancelled by user.".to_string())],
                    is_error: true,
                }],
                created_at: 0.0,
            },
        ];

        app.load_history(&messages);

        assert_eq!(app.conversation.len(), 3);
        assert_eq!(app.conversation[0].role, ConversationRole::User);
        assert_eq!(app.conversation[1].role, ConversationRole::ToolUse);
        assert!(app.conversation[1].content.contains("bash"));
        assert_eq!(app.conversation[2].role, ConversationRole::Error);
        assert_eq!(app.conversation[2].content, "Tool cancelled by user.");
    }

    #[test]
    fn load_history_with_multiple_tool_calls_in_one_turn_renders_indexed_labels() {
        use crate::types::{ContentBlock, Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::ToolUse {
                        id: "t1".to_string(),
                        name: "bash".to_string(),
                        input: serde_json::json!({"command": "ls"}),
                        signature: None,
                    },
                    ContentBlock::ToolUse {
                        id: "t2".to_string(),
                        name: "bash".to_string(),
                        input: serde_json::json!({"command": "pwd"}),
                        signature: None,
                    },
                    ContentBlock::ToolUse {
                        id: "t3".to_string(),
                        name: "bash".to_string(),
                        input: serde_json::json!({"command": "whoami"}),
                        signature: None,
                    },
                ],
                created_at: 0.0,
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::ToolResult {
                        tool_use_id: "t1".to_string(),
                        content: vec![ContentBlock::Text("file.txt".to_string())],
                        is_error: false,
                    },
                    ContentBlock::ToolResult {
                        tool_use_id: "t2".to_string(),
                        content: vec![ContentBlock::Text("/home/user".to_string())],
                        is_error: false,
                    },
                    ContentBlock::ToolResult {
                        tool_use_id: "t3".to_string(),
                        content: vec![ContentBlock::Text("alice".to_string())],
                        is_error: false,
                    },
                ],
                created_at: 0.0,
            },
        ];

        app.load_history(&messages);

        let tool_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::ToolUse)
            .collect();
        assert_eq!(tool_entries.len(), 3, "expected 3 tool use entries");
        assert_eq!(
            tool_entries[0].tool_index,
            Some(1),
            "first tool use should have index 1"
        );
        assert_eq!(
            tool_entries[1].tool_index,
            Some(2),
            "second tool use should have index 2"
        );
        assert_eq!(
            tool_entries[2].tool_index,
            Some(3),
            "third tool use should have index 3"
        );

        let result_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::ToolResult)
            .collect();
        assert_eq!(result_entries.len(), 3, "expected 3 tool result entries");
        assert_eq!(
            result_entries[0].tool_index,
            Some(1),
            "first result should have index 1"
        );
        assert_eq!(
            result_entries[1].tool_index,
            Some(2),
            "second result should have index 2"
        );
        assert_eq!(
            result_entries[2].tool_index,
            Some(3),
            "third result should have index 3"
        );
    }

    #[test]
    fn tool_confirmation_required_index_is_threaded_to_entry_on_approval() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        // Simulate receiving a ToolConfirmationRequired for tool index 3.
        let event = AgentEvent::ToolConfirmationRequired {
            id: "t3".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            index: 3,
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        // The app is now in ToolConfirmation state with index=3.
        assert!(matches!(
            &app.state,
            AppState::ToolConfirmation { index: 3, .. }
        ));

        // Simulate approval: build the entry as the confirmation handler would.
        let (name, input, index) = match &app.state {
            AppState::ToolConfirmation { name, input, index } => {
                (name.clone(), input.clone(), *index)
            }
            _ => panic!("expected ToolConfirmation state"),
        };
        let entry = app.tool_use_entry_indexed(&name, &input, 80, Some(index), "");
        assert_eq!(
            entry.tool_index,
            Some(3),
            "approved tool entry must carry index 3"
        );
    }

    #[test]
    fn load_history_with_empty_messages_does_nothing() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.load_history(&[]);
        assert!(app.conversation.is_empty());
        assert_eq!(app.usage.input_tokens, 0);
        assert_eq!(app.usage.output_tokens, 0);
        assert!(!app.usage.is_estimated);
    }

    #[test]
    fn load_history_seeds_estimated_usage() {
        use crate::types::{Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let messages = vec![
            Message::text(Role::User, "a".repeat(400)),
            Message::text(Role::Assistant, "b".repeat(200)),
        ];
        app.load_history(&messages);

        assert!(
            app.usage.is_estimated,
            "usage should be flagged as estimated"
        );
        assert!(
            app.usage.input_tokens > 0,
            "input tokens should be non-zero"
        );
        assert!(
            app.usage.output_tokens > 0,
            "output tokens should be non-zero"
        );
        assert_eq!(
            app.last_input_total, app.usage.input_tokens as u32,
            "last_input_total should match estimated input tokens"
        );
    }

    #[test]
    fn real_usage_event_after_load_history_clears_estimated_flag() {
        use crate::types::{Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.load_history(&[Message::text(Role::User, "hello world".to_string())]);
        assert!(app.usage.is_estimated);

        let event = AgentEvent::Usage {
            input_tokens: app.last_input_total + 20,
            output_tokens: 30,
            stop_reason: "end_turn".to_string(),
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        assert!(
            !app.usage.is_estimated,
            "real Usage event should clear estimated flag"
        );
    }

    #[test]
    fn sessions_command_transitions_app_to_session_picker_state() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.session_picker = Some(crate::frontend::tui::SessionPicker::new(vec![], false));
        app.set_state(AppState::SessionPicker);
        assert_eq!(app.state, AppState::SessionPicker);
        assert!(app.session_picker.is_some());
    }

    #[test]
    fn session_picker_close_transitions_back_to_input() {
        use crate::frontend::tui::SessionPickerAction;
        use crate::session::SessionSummary;
        use std::time::SystemTime;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let summaries = vec![SessionSummary {
            id: "01900000-0000-7000-0000-000000000001".to_string(),
            first_user_message: "hello".to_string(),
            created_at: SystemTime::UNIX_EPOCH,
        }];
        app.session_picker = Some(crate::frontend::tui::SessionPicker::new(summaries, false));
        app.set_state(AppState::SessionPicker);

        // simulate Close action
        let picker = app.session_picker.as_mut().expect("picker");
        let action = picker.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Char('q'),
            crossterm::event::KeyModifiers::NONE,
        ));
        assert_eq!(action, SessionPickerAction::Close);

        // apply the action
        if matches!(action, SessionPickerAction::Close) {
            app.session_picker = None;
            app.set_state(AppState::Input);
        }

        assert_eq!(app.state, AppState::Input);
        assert!(app.session_picker.is_none());
    }

    #[test]
    fn session_picker_esc_also_closes() {
        use crate::frontend::tui::SessionPickerAction;
        use crate::session::SessionSummary;
        use std::time::SystemTime;

        let summaries = vec![SessionSummary {
            id: "01900000-0000-7000-0000-000000000001".to_string(),
            first_user_message: "hello".to_string(),
            created_at: SystemTime::UNIX_EPOCH,
        }];
        let mut picker = crate::frontend::tui::SessionPicker::new(summaries, false);
        let action = picker.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Esc,
            crossterm::event::KeyModifiers::NONE,
        ));
        assert_eq!(action, SessionPickerAction::Close);
    }

    #[tokio::test]
    async fn session_picker_select_clears_conversation_and_reloads_history() {
        use crate::agent::Agent;
        use crate::backend::LlmBackend;
        use crate::types::*;
        use async_trait::async_trait;
        use std::sync::Arc;

        struct StubBackend;

        #[async_trait]
        impl LlmBackend for StubBackend {
            async fn send_message(
                &self,
                _messages: &[Message],
                _config: &RequestConfig,
            ) -> anyhow::Result<BoxStream<anyhow::Result<StreamEvent>>> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let dir = tempfile::TempDir::new().expect("temp dir");
        let dir_path = dir.keep();

        // Create session with a known message
        let session = crate::session::Session::new(None, dir_path.clone())
            .await
            .expect("session");
        session
            .conversation()
            .insert_message(&Message::text(Role::User, "loaded message".to_string()))
            .await
            .expect("insert");

        let initial_session = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::session::Session::new(None, dir_path.clone())
                .await
                .expect("initial session"),
        ));
        let agent = Arc::new(
            Agent::new(
                Box::new(StubBackend),
                RequestConfig {
                    model: "test".to_string(),
                    max_tokens: 1024,
                    ..Default::default()
                },
                initial_session,
            )
            .await,
        );

        let mut app = App::new(agent.tools());
        // pre-populate conversation with stale data
        app.conversation.push(ConversationEntry::new(
            ConversationRole::User,
            "old message".to_string(),
            String::new(),
        ));
        app.scroll_offset = 10;

        // simulate selecting the session
        let history = session
            .conversation()
            .load_history()
            .await
            .expect("load history");
        app.conversation.clear();
        app.current_response.clear();
        app.scroll_offset = 0;
        app.load_history(&history);
        agent.load_session(session).await;

        assert_eq!(app.conversation.len(), 1);
        assert_eq!(app.conversation[0].content, "loaded message");
        assert_eq!(app.scroll_offset, 0);
    }

    #[tokio::test]
    async fn session_picker_load_more_appends_next_page() {
        use crate::agent::Agent;
        use crate::backend::LlmBackend;
        use crate::frontend::tui::SessionPickerAction;
        use crate::session::{enumerate_sessions, hydrate_sessions};
        use crate::types::*;
        use async_trait::async_trait;
        use std::sync::Arc;

        struct StubBackend;

        #[async_trait]
        impl LlmBackend for StubBackend {
            async fn send_message(
                &self,
                _messages: &[Message],
                _config: &RequestConfig,
            ) -> anyhow::Result<BoxStream<anyhow::Result<StreamEvent>>> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let dir = tempfile::TempDir::new().expect("temp dir");
        let dir_path = dir.keep();

        // Create 3 sessions
        for i in 0..3 {
            let s = crate::session::Session::new(None, dir_path.clone())
                .await
                .expect("create");
            s.conversation()
                .insert_message(&Message::text(Role::User, format!("msg {i}")))
                .await
                .expect("insert");
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let refs = enumerate_sessions(&dir_path).await.expect("enumerate");
        assert_eq!(refs.len(), 3);

        // First page: 2 sessions, has_more=true (1 remaining)
        let page = hydrate_sessions(&refs[..2]).await;
        let pending: Vec<crate::session::SessionRef> = refs[2..].to_vec();

        let initial_session = Arc::new(tokio::sync::Mutex::new(
            crate::session::Session::new(None, dir_path.clone())
                .await
                .expect("initial session"),
        ));
        let agent = Arc::new(
            Agent::new(
                Box::new(StubBackend),
                RequestConfig {
                    model: "test".to_string(),
                    max_tokens: 1024,
                    ..Default::default()
                },
                initial_session,
            )
            .await,
        );
        let mut app = App::new(agent.tools());
        app.session_picker = Some(crate::frontend::tui::SessionPicker::new(page, true));
        app.pending_session_refs = pending;
        app.set_state(AppState::SessionPicker);

        // Verify LoadMore sentinel exists — navigate to last item and press Enter
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let picker = app.session_picker.as_mut().expect("picker");
        // Navigate to last row (2 sessions + 1 sentinel = 3 total, index 2)
        for _ in 0..2 {
            picker.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE));
        }
        let action = picker.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(action, SessionPickerAction::LoadMore);

        // Simulate LoadMore action: hydrate remaining ref and extend
        let next_page = hydrate_sessions(&app.pending_session_refs).await;
        app.pending_session_refs.clear();
        if let Some(ref mut picker) = app.session_picker {
            picker.extend(next_page, false);
        }

        // Verify: sentinel gone, 3 sessions total
        let picker = app.session_picker.as_mut().expect("picker");
        // Navigate to last row and press Enter — should now be Select, not LoadMore
        // Move to top first
        picker.move_up();
        picker.move_up();
        // Move to bottom again (3 sessions total now)
        for _ in 0..5 {
            picker.move_down();
        }
        let action = picker.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        match action {
            SessionPickerAction::Select(id) => {
                assert!(
                    refs.iter().any(|r| r.id == id),
                    "selected id should be a real session"
                );
            }
            other => panic!("expected Select after LoadMore, got {other:?}"),
        }
    }

    #[test]
    fn session_picker_select_returns_selected_id() {
        use crate::frontend::tui::SessionPickerAction;
        use crate::session::SessionSummary;
        use std::time::SystemTime;

        let summaries = vec![SessionSummary {
            id: "01900000-0000-7000-0000-000000000001".to_string(),
            first_user_message: "hello".to_string(),
            created_at: SystemTime::UNIX_EPOCH,
        }];
        let mut picker = crate::frontend::tui::SessionPicker::new(summaries, false);
        let action = picker.handle_key(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Enter,
            crossterm::event::KeyModifiers::NONE,
        ));
        assert_eq!(
            action,
            SessionPickerAction::Select("01900000-0000-7000-0000-000000000001".to_string())
        );
    }

    #[test]
    fn add_info_message_adds_entry() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.add_info_message("# Welcome\n\nHello!".to_string());
        assert_eq!(app.conversation.len(), 1);
        assert_eq!(app.conversation[0].role, ConversationRole::Info);
        assert_eq!(app.conversation[0].content, "# Welcome\n\nHello!");
    }

    #[test]
    fn render_splash_snapshot() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        let backend = ratatui::backend::TestBackend::new(60, 20);
        let mut terminal = ratatui::Terminal::new(backend).expect("terminal creation");
        terminal
            .draw(|frame| {
                render_app(&mut app, frame);
            })
            .expect("draw");

        let mut settings = insta::Settings::clone_current();
        settings.add_filter(r"v\d+\.\d+\.\d+", "vVERSION");
        settings.bind(|| insta::assert_snapshot!("render_splash", terminal.backend()));
    }

    #[test]
    fn regression_load_history_edit_file_with_zero_text_width_does_not_mangle_diff() {
        // Regression: load_history is called before the first render, so text_width
        // is 0. Previously this caused hunk headers to be truncated to "…".
        use crate::types::{ContentBlock, Message, Role};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert_eq!(app.text_width, 0, "text_width starts at 0");

        let messages = vec![Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "t1".to_string(),
                name: "edit_file".to_string(),
                input: serde_json::json!({
                    "path": "src/main.rs",
                    "old_string": "let x = 1;",
                    "new_string": "let x = 42;"
                }),
                signature: None,
            }],
            created_at: 0.0,
        }];

        app.load_history(&messages);

        assert_eq!(app.conversation.len(), 1);
        // The diff entry must contain "@@" somewhere (not "…") — verifies the
        // hunk header was not mangled by truncation at width=0.
        let all_content: String = app.conversation[0]
            .lines()
            .iter()
            .flat_map(|l| l.spans.iter())
            .map(|s| s.content.as_ref())
            .collect();
        assert!(
            all_content.contains("@@"),
            "hunk header should contain '@@', got: {all_content:?}"
        );
    }

    #[test]
    fn edit_file_tool_use_entry_produces_diff_rendered_lines() {
        let app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let input = serde_json::json!({
            "path": "src/main.rs",
            "old_string": "let x = 1;",
            "new_string": "let x = 42;"
        });
        let entry = app.tool_use_entry_indexed("edit_file", &input, 80, None, "");
        assert_eq!(entry.role, ConversationRole::ToolUse);
        // The diff renderer produces spans with colour styles; verify that
        // at least one span has a coloured foreground (indicating diff styling)
        // rather than plain un-styled content.
        let has_coloured_span = entry.lines().iter().any(|l| {
            l.spans
                .iter()
                .any(|s| s.style.fg.is_some() || s.style.bg.is_some())
        });
        assert!(
            has_coloured_span,
            "edit_file tool use should produce diff-styled spans"
        );
    }

    #[test]
    fn write_file_tool_use_entry_produces_diff_rendered_lines() {
        let app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let input = serde_json::json!({
            "path": "hello.txt",
            "content": "Hello, world!\n"
        });
        let entry = app.tool_use_entry_indexed("write_file", &input, 80, None, "");
        assert_eq!(entry.role, ConversationRole::ToolUse);
        // write_file renders as a syntax-highlighted code block (green + markers)
        let has_plus_marker = entry
            .lines()
            .iter()
            .any(|l| l.spans.iter().any(|s| s.content.as_ref() == "+"));
        assert!(
            has_plus_marker,
            "write_file tool use should render with '+' markers"
        );
    }

    #[test]
    fn regression_non_diff_tool_use_still_renders_via_markdown() {
        let app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let input = serde_json::json!({"command": "ls -la"});
        let entry = app.tool_use_entry_indexed("bash", &input, 80, None, "");
        assert_eq!(entry.role, ConversationRole::ToolUse);
        // The content (markdown string) should mention the tool name.
        assert!(
            entry.content.contains("bash") || entry.content.contains("ls"),
            "bash tool use content should contain command info"
        );
    }

    #[test]
    fn handle_agent_event_edit_file_uses_diff_renderer() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.text_width = 80;

        let event = AgentEvent::ToolUseReceived {
            id: "t1".to_string(),
            name: "edit_file".to_string(),
            input: serde_json::json!({
                "path": "src/lib.rs",
                "old_string": "fn old() {}",
                "new_string": "fn new() {}"
            }),
            index: 1,
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        assert_eq!(app.conversation.len(), 1);
        assert_eq!(app.conversation[0].role, ConversationRole::ToolUse);
        // Diff rendering uses coloured spans; at least one must have colour
        let has_coloured = app.conversation[0].lines().iter().any(|l| {
            l.spans
                .iter()
                .any(|s| s.style.fg.is_some() || s.style.bg.is_some())
        });
        assert!(
            has_coloured,
            "edit_file event should render with diff colours"
        );
    }

    #[tokio::test]
    async fn model_command_updates_agent_model() {
        use crate::agent::Agent;
        use crate::backend::LlmBackend;
        use crate::types::*;
        use async_trait::async_trait;
        use std::sync::Arc;

        struct StubBackend;

        #[async_trait]
        impl LlmBackend for StubBackend {
            async fn send_message(
                &self,
                _messages: &[Message],
                _config: &RequestConfig,
            ) -> anyhow::Result<BoxStream<anyhow::Result<StreamEvent>>> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let dir = tempfile::TempDir::new().expect("temp dir");
        let session = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::session::Session::new(None, dir.keep())
                .await
                .expect("test session"),
        ));
        let agent = Arc::new(
            Agent::new(
                Box::new(StubBackend),
                RequestConfig {
                    model: "claude-original".to_string(),
                    max_tokens: 1024,
                    ..Default::default()
                },
                session,
            )
            .await,
        );

        agent.set_model("claude-new-model".to_string());
        assert_eq!(agent.model(), "claude-new-model");
    }

    #[tokio::test]
    async fn model_command_empty_name_does_not_update_model() {
        use crate::agent::Agent;
        use crate::backend::LlmBackend;
        use crate::types::*;
        use async_trait::async_trait;
        use std::sync::Arc;

        struct StubBackend;

        #[async_trait]
        impl LlmBackend for StubBackend {
            async fn send_message(
                &self,
                _messages: &[Message],
                _config: &RequestConfig,
            ) -> anyhow::Result<BoxStream<anyhow::Result<StreamEvent>>> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let dir = tempfile::TempDir::new().expect("temp dir");
        let session = std::sync::Arc::new(tokio::sync::Mutex::new(
            crate::session::Session::new(None, dir.keep())
                .await
                .expect("test session"),
        ));
        let agent = Arc::new(
            Agent::new(
                Box::new(StubBackend),
                RequestConfig {
                    model: "claude-original".to_string(),
                    max_tokens: 1024,
                    ..Default::default()
                },
                session,
            )
            .await,
        );

        // "/model " with no name: the UI guards against empty model name
        let model_name = "  ".trim().to_string();
        if !model_name.is_empty() {
            agent.set_model(model_name);
        }
        assert_eq!(
            agent.model(),
            "claude-original",
            "model should be unchanged for blank input"
        );
    }

    // ── Cancellation / Esc behaviour ─────────────────────────────────────

    fn esc_key() -> KeyEvent {
        KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)
    }

    fn ctrl_c_key() -> KeyEvent {
        KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
    }

    #[test]
    fn esc_during_streaming_sets_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token.clone());
        app.set_state(AppState::Streaming);

        let d = app.application_command(&esc_key());
        assert_eq!(d, KeyDisposition::Consumed);

        assert!(token.is_cancelled());
        assert!(
            app.interrupt_requested,
            "Esc in Streaming must set interrupt_requested"
        );
    }

    #[test]
    fn esc_in_input_state_is_passthrough() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token.clone());
        app.set_state(AppState::Input);
        app.set_input("hello");

        let d = app.application_command(&esc_key());
        assert_eq!(
            d,
            KeyDisposition::PassThrough,
            "Esc in Input should pass through to the state machine (vim)"
        );

        assert!(
            !token.is_cancelled(),
            "token must not be cancelled in Input state"
        );
        assert_eq!(app.input_text(), "hello", "input buffer must be unchanged");
    }

    #[test]
    fn esc_during_tool_confirmation_sets_interrupt_requested() {
        use futures::channel::mpsc as fmpsc;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let (confirm_tx, mut confirm_rx) = fmpsc::unbounded::<ConfirmationResponse>();
        let token = CancellationToken::new();

        app.confirmation_tx = Some(confirm_tx);
        app.cancel_token = Some(token.clone());
        app.set_state(AppState::ToolConfirmation {
            name: "bash".to_string(),
            input: serde_json::json!({}),
            index: 1,
        });

        let d = app.application_command(&esc_key());
        assert_eq!(d, KeyDisposition::Consumed);

        assert!(
            token.is_cancelled(),
            "cancel token must be fired on Esc in ToolConfirmation"
        );
        let response = confirm_rx.try_recv().expect("should have a response");
        assert_eq!(
            response,
            ConfirmationResponse::Rejected,
            "Esc in ToolConfirmation must send Rejected"
        );
        assert!(
            app.interrupt_requested,
            "Esc in ToolConfirmation must set interrupt_requested"
        );
    }

    #[test]
    fn esc_during_running_bash_sets_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token.clone());
        app.set_state(AppState::RunningBash);

        let d = app.application_command(&esc_key());
        assert_eq!(d, KeyDisposition::Consumed);
        assert!(token.is_cancelled());
        assert!(
            app.interrupt_requested,
            "Esc in RunningBash must set interrupt_requested"
        );
    }

    // ── ctrl+c quit — universal across all states × focuses ─────────────

    #[test]
    fn ctrl_c_quits_from_every_state_and_focus() {
        let states: Vec<AppState> = vec![
            AppState::Input,
            AppState::Streaming,
            AppState::ToolConfirmation {
                name: "bash".to_string(),
                input: serde_json::json!({}),
                index: 1,
            },
            AppState::SessionPicker,
            AppState::TasksPicker,
            AppState::Compacting,
            AppState::RunningBash,
        ];

        for state in &states {
            for focus in &[AppFocus::Input, AppFocus::Conversation] {
                let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
                app.set_state(state.clone());
                app.focus = focus.clone();
                let d = app.application_command(&ctrl_c_key());
                assert_eq!(
                    d,
                    KeyDisposition::Quit,
                    "ctrl+c should Quit from state={state:?} focus={focus:?}"
                );
            }
        }
    }

    // ── pending_w regression: ctrl+c immediately after Ctrl+W ────────────

    #[test]
    fn ctrl_c_quits_immediately_after_ctrl_w() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Input);
        app.focus = AppFocus::Input;

        // Press Ctrl+W — sets pending_w
        let w_key = KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL);
        let d = app.focus_command(&w_key);
        assert_eq!(d, KeyDisposition::Consumed);
        assert!(app.pending_w, "pending_w should be set after Ctrl+W");

        // Press Ctrl+C — application_command is checked first, so it must Quit
        // regardless of pending_w.
        let d = app.application_command(&ctrl_c_key());
        assert_eq!(
            d,
            KeyDisposition::Quit,
            "ctrl+c must Quit even when pending_w is set"
        );
    }

    #[test]
    fn ctrl_c_quits_immediately_after_ctrl_w_conversation_focus() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        app.focus = AppFocus::Conversation;

        let w_key = KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL);
        let _ = app.focus_command(&w_key);
        assert!(app.pending_w);

        let d = app.application_command(&ctrl_c_key());
        assert_eq!(d, KeyDisposition::Quit);
    }

    // ── Esc during streaming under conversation focus (bug fix) ──────────

    #[test]
    fn esc_cancels_stream_under_conversation_focus() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token.clone());
        app.set_state(AppState::Streaming);
        app.focus = AppFocus::Conversation;

        let d = app.application_command(&esc_key());
        assert_eq!(d, KeyDisposition::Consumed);
        assert!(token.is_cancelled());
    }

    // ── focus_command behavior preservation ────────────────────────────

    #[test]
    fn focus_command_conversation_consumes_unconsumed_keys() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Input);
        app.focus = AppFocus::Conversation;

        let d = app.focus_command(&KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE));
        assert_eq!(d, KeyDisposition::Consumed);
    }

    #[test]
    fn focus_command_input_passes_through_ordinary_keys() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Input);
        app.focus = AppFocus::Input;

        let d = app.focus_command(&KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE));
        assert_eq!(d, KeyDisposition::PassThrough);
    }

    #[test]
    fn focus_command_conversation_ctrl_u_scrolls() {
        let mut app = app_with_content(10);
        app.set_state(AppState::Input);
        app.focus = AppFocus::Conversation;

        let d = app.focus_command(&KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert_eq!(d, KeyDisposition::Consumed);
        assert!(app.scroll_offset > 0, "ctrl+u should scroll up");
    }

    #[test]
    fn focus_command_conversation_ctrl_d_scrolls() {
        let mut app = app_with_content(10);
        app.set_state(AppState::Input);
        app.focus = AppFocus::Conversation;
        app.scroll_offset = 20;

        let d = app.focus_command(&KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert_eq!(d, KeyDisposition::Consumed);
        assert_eq!(
            app.scroll_offset, 15,
            "ctrl+d should scroll down by half page"
        );
    }

    #[test]
    fn focus_command_ctrl_w_switches_focus_to_conversation() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Input);
        app.focus = AppFocus::Input;

        let w_key = KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL);
        let d = app.focus_command(&w_key);
        assert_eq!(d, KeyDisposition::Consumed);
        assert!(app.pending_w);

        let k_key = KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE);
        let d = app.focus_command(&k_key);
        assert_eq!(d, KeyDisposition::Consumed);
        assert_eq!(app.focus, AppFocus::Conversation);
        assert!(!app.pending_w, "pending_w should be cleared after chord");
    }

    #[test]
    fn focus_command_ctrl_w_then_j_switches_to_input() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Input);
        app.focus = AppFocus::Conversation;

        let w_key = KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL);
        let _ = app.focus_command(&w_key);

        let j_key = KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE);
        let d = app.focus_command(&j_key);
        assert_eq!(d, KeyDisposition::Consumed);
        assert_eq!(app.focus, AppFocus::Input);
        assert!(!app.pending_w);
    }

    // ── pending_w cleared by set_state ──────────────────────────────────

    #[test]
    fn set_state_clears_pending_w() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.pending_w = true;

        app.set_state(AppState::Streaming);
        assert!(!app.pending_w, "Streaming state should clear pending_w");

        app.pending_w = true;
        app.set_state(AppState::Input);
        assert!(!app.pending_w, "Input state should clear pending_w");
    }

    #[test]
    fn reset_for_session_switch_clears_pending_w() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.pending_w = true;
        app.activity_start = Some(std::time::Instant::now());
        app.reset_for_session_switch();
        assert!(
            !app.pending_w,
            "pending_w should be false after reset_for_session_switch"
        );
    }

    #[test]
    fn handle_agent_event_interrupted_with_partial_text_appends_entry() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);

        let event = AgentEvent::Interrupted {
            partial_text: "partial response".to_string(),
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        assert_eq!(
            app.state,
            AppState::Input,
            "should return to Input after Interrupted"
        );
        assert!(
            app.current_response.is_empty(),
            "current_response should be cleared"
        );
        assert!(
            app.conversation
                .iter()
                .any(|e| e.content.contains("partial response")),
            "conversation should contain partial text"
        );
        assert!(
            app.conversation
                .iter()
                .any(|e| e.content.contains("interrupted")),
            "conversation entry should be marked as interrupted"
        );
    }

    #[test]
    fn handle_agent_event_interrupted_with_empty_text_appends_info_entry() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);

        let event = AgentEvent::Interrupted {
            partial_text: String::new(),
        };
        handle_agent_event(&mut app, event, None).expect("handle event");

        assert_eq!(app.state, AppState::Input);
        assert!(
            app.conversation
                .iter()
                .any(|e| e.content.contains("interrupted")),
            "conversation should show interrupted marker even for empty partial text"
        );
    }

    #[test]
    fn handle_agent_event_interrupted_clears_cancel_token() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token);
        app.set_state(AppState::Streaming);

        handle_agent_event(
            &mut app,
            AgentEvent::Interrupted {
                partial_text: String::new(),
            },
            None,
        )
        .expect("handle event");

        assert!(
            app.cancel_token.is_none(),
            "cancel_token should be cleared after Interrupted"
        );
    }

    #[test]
    fn handle_agent_event_interrupted_clears_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        app.interrupt_requested = true;

        handle_agent_event(
            &mut app,
            AgentEvent::Interrupted {
                partial_text: "partial".to_string(),
            },
            None,
        )
        .expect("handle event");

        assert!(
            !app.interrupt_requested,
            "Interrupted must clear interrupt_requested"
        );
    }

    #[test]
    fn response_complete_clears_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        app.streaming_timestamp = "[20250101-1200]".to_string();
        app.interrupt_requested = true;

        handle_agent_event(
            &mut app,
            AgentEvent::ResponseComplete("done".to_string()),
            None,
        )
        .expect("handle event");

        assert!(
            !app.interrupt_requested,
            "ResponseComplete (finish_turn_reset) must clear interrupt_requested"
        );
    }

    #[test]
    fn bash_command_complete_clears_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::RunningBash);
        app.interrupt_requested = true;

        handle_agent_event(
            &mut app,
            AgentEvent::BashCommandComplete { is_error: true },
            None,
        )
        .expect("handle event");

        assert!(
            !app.interrupt_requested,
            "BashCommandComplete must clear interrupt_requested via set_state(Input)"
        );
    }

    #[test]
    fn deltas_dropped_while_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        app.interrupt_requested = true;

        handle_agent_event(
            &mut app,
            AgentEvent::TokenReceived("stale ".to_string()),
            None,
        )
        .expect("handle event");
        handle_agent_event(
            &mut app,
            AgentEvent::ThinkingReceived("stale thinking".to_string()),
            None,
        )
        .expect("handle event");

        assert!(
            app.current_response.is_empty(),
            "TokenReceived must be dropped while interrupt is pending"
        );
        assert!(
            app.current_thinking.is_empty(),
            "ThinkingReceived must be dropped while interrupt is pending"
        );
    }

    #[test]
    fn set_state_clears_interrupt_requested() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.interrupt_requested = true;

        app.set_state(AppState::Input);
        assert!(!app.interrupt_requested, "Input should clear the flag");

        app.interrupt_requested = true;
        app.set_state(AppState::Streaming);
        assert!(!app.interrupt_requested, "Streaming should clear the flag");

        app.interrupt_requested = true;
        app.set_state(AppState::ToolConfirmation {
            name: "bash".to_string(),
            input: serde_json::json!({}),
            index: 1,
        });
        assert!(
            !app.interrupt_requested,
            "ToolConfirmation should clear the flag"
        );
    }

    #[tokio::test]
    async fn drain_pending_deltas_drops_deltas_until_terminal_event() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        app.interrupt_requested = true;
        let (tx, mut rx) = mpsc::channel::<AgentEvent>(100);

        tx.send(AgentEvent::TokenReceived("a".to_string()))
            .await
            .expect("send a");
        tx.send(AgentEvent::TokenReceived("b".to_string()))
            .await
            .expect("send b");
        tx.send(AgentEvent::Interrupted {
            partial_text: "agent partial text".to_string(),
        })
        .await
        .expect("send interrupted");
        tx.send(AgentEvent::TokenReceived("stays queued".to_string()))
            .await
            .expect("send trailing");
        drop(tx);

        let dispatched = drain_pending_deltas(
            &app,
            AgentEvent::TokenReceived("pending".to_string()),
            &mut rx,
        )
        .expect("terminal event should be dispatched");
        assert!(
            matches!(dispatched, AgentEvent::Interrupted { .. }),
            "draining must stop at the first non-delta event"
        );
        handle_agent_event(&mut app, dispatched, None).expect("dispatch terminal event");
        assert!(
            app.conversation
                .iter()
                .any(|e| e.content.contains("agent partial text")),
            "Interrupted must be processed (conversation gained the entry)"
        );
        assert_eq!(app.state, AppState::Input, "state must be reset");
        assert!(
            !app.interrupt_requested,
            "processing Interrupted clears the flag"
        );
        assert_eq!(
            app.current_response, "",
            "deltas must not reach current_response"
        );

        let trailing = rx.try_recv().expect("trailing delta should remain queued");
        assert!(
            matches!(trailing, AgentEvent::TokenReceived(_)),
            "events after the terminal event must be left in the channel"
        );
    }

    #[tokio::test]
    async fn drain_pending_deltas_noop_without_interrupt() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        let (tx, mut rx) = mpsc::channel::<AgentEvent>(100);
        tx.send(AgentEvent::Interrupted {
            partial_text: String::new(),
        })
        .await
        .expect("send interrupted");
        drop(tx);

        let dispatched =
            drain_pending_deltas(&app, AgentEvent::TokenReceived("x".to_string()), &mut rx)
                .expect("event must pass through");
        assert!(
            matches!(dispatched, AgentEvent::TokenReceived(_)),
            "without a pending interrupt the pending event is returned untouched"
        );
        assert_eq!(app.conversation.len(), 0, "channel must not be touched");
        assert!(rx.try_recv().is_ok(), "queued event must stay queued");
    }

    #[test]
    fn reset_for_session_switch_clears_pending_g() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.pending_g = true;
        app.activity_start = Some(std::time::Instant::now());
        app.reset_for_session_switch();
        assert!(
            !app.pending_g,
            "pending_g should be false after reset_for_session_switch"
        );
        assert!(
            app.activity_start.is_none(),
            "reset_for_session_switch should clear activity_start"
        );
    }

    #[test]
    fn set_state_non_input_clears_pending_g() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.pending_g = true;

        app.set_state(AppState::Streaming);
        assert!(!app.pending_g, "Streaming state should clear pending_g");
        assert!(
            app.activity_start.is_some(),
            "Streaming should set activity_start"
        );

        app.pending_g = true;
        app.set_state(AppState::SessionPicker);
        assert!(!app.pending_g, "SessionPicker state should clear pending_g");

        app.pending_g = true;
        app.set_state(AppState::TasksPicker);
        assert!(!app.pending_g, "TasksPicker state should clear pending_g");

        app.pending_g = true;
        app.set_state(AppState::ToolConfirmation {
            name: "bash".to_string(),
            input: serde_json::json!({}),
            index: 1,
        });
        assert!(
            !app.pending_g,
            "ToolConfirmation state should clear pending_g"
        );

        app.pending_g = true;
        app.set_state(AppState::Compacting);
        assert!(!app.pending_g, "Compacting state should clear pending_g");
        assert!(
            app.activity_start.is_some(),
            "Compacting should set activity_start"
        );
    }

    #[test]
    fn set_state_input_clears_activity_start() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        assert!(
            app.activity_start.is_some(),
            "Streaming should set activity_start"
        );
        app.set_state(AppState::Input);
        assert!(
            app.activity_start.is_none(),
            "Input should clear activity_start"
        );
    }

    #[test]
    fn set_state_input_resets_to_insert() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.input.set_text("hello");
        app.input.input(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Esc,
            crossterm::event::KeyModifiers::NONE,
        ));
        assert!(app.input.is_normal(), "should be in Normal mode after Esc");
        app.input.input(crossterm::event::KeyEvent::new(
            crossterm::event::KeyCode::Char('d'),
            crossterm::event::KeyModifiers::NONE,
        ));

        app.set_state(AppState::Input);
        assert_eq!(
            app.input.vim_mode(),
            hjkl_form::VimMode::Insert,
            "set_state(Input) should reset to Insert mode"
        );
        assert_eq!(
            app.input.text(),
            "hello",
            "text should be preserved across reset"
        );
    }

    #[test]
    fn set_state_running_bash_sets_activity_start() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::RunningBash);
        assert!(
            app.activity_start.is_some(),
            "RunningBash should set activity_start"
        );
    }

    #[test]
    fn compacting_state_sets_compacting_input_mode() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Compacting);
        assert_eq!(app.input.mode(), &AppMode::Compacting);
    }

    #[test]
    fn compaction_complete_event_is_noop_in_handler() {
        // CompactionComplete is handled directly in run_app, not in handle_agent_event.
        // The handler match arm is a no-op to satisfy exhaustiveness.
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Compacting);

        handle_agent_event(
            &mut app,
            AgentEvent::CompactionComplete {
                summary: "test".to_string(),
                is_error: false,
            },
            None,
        )
        .expect("handle event should not error");

        // State should NOT change — it stays Compacting because the real
        // handling happens in the main loop, not in handle_agent_event.
        assert_eq!(app.state, AppState::Compacting);
        assert!(
            app.conversation.is_empty(),
            "handle_agent_event should not modify conversation for CompactionComplete"
        );
    }

    #[test]
    fn handle_agent_event_auto_compact_triggered_is_noop() {
        // AutoCompactTriggered is handled in run_app, not in handle_agent_event.
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert!(app.conversation.is_empty());

        handle_agent_event(
            &mut app,
            AgentEvent::AutoCompactTriggered {
                current_tokens: 60000,
                threshold: 50000,
            },
            None,
        )
        .expect("handle event should not error");

        assert!(
            app.conversation.is_empty(),
            "handle_agent_event should not push a conversation entry for AutoCompactTriggered"
        );
    }

    #[test]
    fn compacting_state_clears_cancel_token_and_confirmation_tx() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Compacting);
        // Compacting state should not have these set, but verifying
        // that the state transition is clean
        assert!(app.confirmation_tx.is_none());
        assert!(app.cancel_token.is_none());
    }

    // ── Thinking handler tests (Finding 7) ────────────────────────────────

    #[test]
    fn thinking_received_accumulates_into_current_thinking() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert!(app.current_thinking.is_empty());

        handle_agent_event(
            &mut app,
            AgentEvent::ThinkingReceived("reasoning step 1".to_string()),
            None,
        )
        .expect("handle event");
        assert_eq!(app.current_thinking, "reasoning step 1");

        handle_agent_event(
            &mut app,
            AgentEvent::ThinkingReceived(" reasoning step 2".to_string()),
            None,
        )
        .expect("handle event");
        assert_eq!(
            app.current_thinking, "reasoning step 1 reasoning step 2",
            "thinking should accumulate"
        );
    }

    #[test]
    fn thinking_received_then_response_complete_creates_thinking_entry() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        handle_agent_event(
            &mut app,
            AgentEvent::ThinkingReceived("my thoughts".to_string()),
            None,
        )
        .expect("handle thinking");
        handle_agent_event(
            &mut app,
            AgentEvent::ResponseComplete("my answer".to_string()),
            None,
        )
        .expect("handle complete");

        let thinking_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::Thinking)
            .collect();
        assert_eq!(thinking_entries.len(), 1, "should have one thinking entry");
        assert_eq!(thinking_entries[0].content, "my thoughts");

        let assistant_entries: Vec<_> = app
            .conversation
            .iter()
            .filter(|e| e.role == ConversationRole::Assistant)
            .collect();
        assert_eq!(
            assistant_entries.len(),
            1,
            "should have one assistant entry"
        );
        assert_eq!(assistant_entries[0].content, "my answer");

        assert!(
            app.current_thinking.is_empty(),
            "current_thinking should be cleared after ResponseComplete"
        );
    }

    #[test]
    fn thinking_cleared_on_error_event() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        handle_agent_event(
            &mut app,
            AgentEvent::ThinkingReceived("partial thinking".to_string()),
            None,
        )
        .expect("handle thinking");
        assert!(!app.current_thinking.is_empty());

        handle_agent_event(&mut app, AgentEvent::Error("error".to_string()), None)
            .expect("handle error");

        assert!(
            app.current_thinking.is_empty(),
            "current_thinking should be cleared on Error"
        );
    }

    #[test]
    fn tui_retry_stays_in_streaming() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token.clone());
        app.set_state(AppState::Streaming);

        handle_agent_event(
            &mut app,
            AgentEvent::Retrying("max tokens exceeded".to_string()),
            None,
        )
        .expect("handle retrying");

        assert_eq!(
            app.state,
            AppState::Streaming,
            "state must remain Streaming after Retrying"
        );
        assert!(
            app.cancel_token.is_some(),
            "cancel_token must be preserved after Retrying"
        );
        assert!(
            app.conversation
                .iter()
                .any(|e| e.content.contains("max tokens exceeded")),
            "conversation should contain the retry error message"
        );
    }

    #[test]
    fn tui_error_exits_streaming() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let token = CancellationToken::new();
        app.cancel_token = Some(token);
        app.set_state(AppState::Streaming);

        handle_agent_event(&mut app, AgentEvent::Error("fatal error".to_string()), None)
            .expect("handle error");

        assert_eq!(
            app.state,
            AppState::Input,
            "state must be Input after Error"
        );
        assert!(
            app.cancel_token.is_none(),
            "cancel_token must be cleared after Error"
        );
    }

    #[test]
    fn thinking_cleared_on_interrupted_event() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        handle_agent_event(
            &mut app,
            AgentEvent::ThinkingReceived("thinking before interrupt".to_string()),
            None,
        )
        .expect("handle thinking");

        handle_agent_event(
            &mut app,
            AgentEvent::Interrupted {
                partial_text: "partial".to_string(),
            },
            None,
        )
        .expect("handle interrupted");

        assert!(
            app.current_thinking.is_empty(),
            "current_thinking should be cleared on Interrupted"
        );
    }

    #[test]
    fn extract_last_thinking_line_basic() {
        assert_eq!(
            extract_last_thinking_line("line1\nline2\nline3"),
            Some("line3")
        );
    }

    #[test]
    fn extract_last_thinking_line_trailing_newlines() {
        assert_eq!(
            extract_last_thinking_line("line1\nline2\n\n  \n"),
            Some("line2")
        );
    }

    #[test]
    fn extract_last_thinking_line_empty() {
        assert_eq!(extract_last_thinking_line(""), None);
    }

    #[test]
    fn extract_last_thinking_line_whitespace_only() {
        assert_eq!(extract_last_thinking_line("   \n  \n  "), None);
    }

    #[test]
    fn render_running_bash_snapshot() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::RunningBash);
        app.conversation.push(ConversationEntry::new_indexed(
            ConversationRole::ToolUse,
            "**bash**\n```sh\necho hi\n```".to_string(),
            1,
            String::new(),
        ));

        let backend = ratatui::backend::TestBackend::new(60, 20);
        let mut terminal = ratatui::Terminal::new(backend).expect("terminal creation");
        terminal
            .draw(|frame| {
                render_app(&mut app, frame);
            })
            .expect("draw");

        insta::assert_snapshot!("render_running_bash", terminal.backend());
    }

    #[test]
    fn extract_last_thinking_line_single_line() {
        assert_eq!(extract_last_thinking_line("only line"), Some("only line"));
    }

    #[test]
    fn tui_retry_state_renders() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);
        app.conversation.push(ConversationEntry::new(
            ConversationRole::Error,
            "max tokens exceeded — retrying".to_string(),
            String::new(),
        ));

        let backend = ratatui::backend::TestBackend::new(60, 20);
        let mut terminal = ratatui::Terminal::new(backend).expect("terminal creation");
        terminal
            .draw(|frame| {
                render_app(&mut app, frame);
            })
            .expect("draw");

        insta::assert_snapshot!("tui_retry_state_renders", terminal.backend());
    }

    struct StubProvider {
        mappings: Vec<(&'static str, Vec<&'static str>)>,
    }

    impl crate::frontend::tui::completion::CompletionProvider for StubProvider {
        fn matches_trigger(
            &self,
            ctx: &crate::frontend::tui::completion::CompletionContext,
        ) -> bool {
            self.mappings.iter().any(|(prefix, _)| ctx.token == *prefix)
        }

        fn candidates(
            &self,
            ctx: &crate::frontend::tui::completion::CompletionContext,
        ) -> Vec<String> {
            self.mappings
                .iter()
                .find(|(prefix, _)| ctx.token == *prefix)
                .map_or_else(Vec::new, |(_, cands)| {
                    cands.iter().map(|s| (*s).to_string()).collect()
                })
        }
    }

    async fn recv_matching_generation(
        rx: &mut tokio::sync::mpsc::Receiver<crate::frontend::tui::completion::CompletionResult>,
        expected_gen: u64,
    ) -> crate::frontend::tui::completion::CompletionResult {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let res = tokio::time::timeout(remaining, rx.recv())
                .await
                .expect("timed out waiting for CompletionResult")
                .expect("completion channel closed unexpectedly");
            if res.generation == expected_gen {
                return res;
            }
        }
    }

    #[test]
    fn apply_completion_result_ignores_stale_generation() {
        use crate::frontend::tui::completion::CompletionResult;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let current_gen = app.completion_generation();

        app.apply_completion_result(CompletionResult {
            generation: current_gen.wrapping_add(1),
            suggestion: Some("stale".to_string()),
        });
        assert_eq!(app.input.suggestion(), None);

        app.apply_completion_result(CompletionResult {
            generation: current_gen,
            suggestion: Some("fresh".to_string()),
        });
        assert_eq!(app.input.suggestion(), Some("fresh"));
    }

    #[test]
    fn apply_completion_result_gated_by_app_state_and_focus() {
        use crate::frontend::tui::completion::CompletionResult;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        app.set_state(AppState::Streaming);
        let current_gen = app.completion_generation();
        app.apply_completion_result(CompletionResult {
            generation: current_gen,
            suggestion: Some("sug".to_string()),
        });
        assert_eq!(app.input.suggestion(), None);

        app.set_state(AppState::Input);
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        let current_gen = app.completion_generation();
        app.apply_completion_result(CompletionResult {
            generation: current_gen,
            suggestion: Some("sug".to_string()),
        });
        assert_eq!(app.input.suggestion(), None);

        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        app.handle_input_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.input.is_normal());
        let current_gen = app.completion_generation();
        app.apply_completion_result(CompletionResult {
            generation: current_gen,
            suggestion: Some("sug".to_string()),
        });
        assert_eq!(app.input.suggestion(), None);
    }

    #[test]
    fn set_state_clears_active_suggestion_and_invalidates_pre_transition_generation() {
        use crate::frontend::tui::completion::CompletionResult;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let gen_before = app.completion_generation();
        app.apply_completion_result(CompletionResult {
            generation: gen_before,
            suggestion: Some("rontend/".to_string()),
        });
        assert_eq!(app.input.suggestion(), Some("rontend/"));

        app.set_state(AppState::Streaming);
        assert_eq!(app.input.suggestion(), None);
        assert_ne!(app.completion_generation(), gen_before);

        app.set_state(AppState::Input);
        app.apply_completion_result(CompletionResult {
            generation: gen_before,
            suggestion: Some("stale".to_string()),
        });
        assert_eq!(app.input.suggestion(), None);

        let gen_after = app.completion_generation();
        app.apply_completion_result(CompletionResult {
            generation: gen_after,
            suggestion: Some("fresh".to_string()),
        });
        assert_eq!(app.input.suggestion(), Some("fresh"));
    }

    #[tokio::test]
    async fn focus_switch_clears_and_refreshes_completion() {
        use crate::frontend::tui::completion::{Completer, CompletionResult, CompletionWorker};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let mut completer = Completer::new();
        completer.add_tier(vec![Box::new(StubProvider {
            mappings: vec![("./f", vec!["./frontend/"])],
        })]);
        let (worker, mut rx) = CompletionWorker::spawn(completer);
        app.set_completion_worker(worker);

        app.input.set_text("./f");
        app.input.reset_to_insert();
        app.apply_completion_result(CompletionResult {
            generation: app.completion_generation(),
            suggestion: Some("rontend/".to_string()),
        });
        assert_eq!(app.input.suggestion(), Some("rontend/"));

        let gen_before = app.completion_generation();
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(app.input.suggestion(), None);
        assert!(app.completion_generation() > gen_before);

        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );

        let refreshed = recv_matching_generation(&mut rx, app.completion_generation()).await;
        assert_eq!(refreshed.generation, app.completion_generation());
        assert_eq!(refreshed.suggestion, Some("rontend/".to_string()));
    }

    #[tokio::test]
    async fn input_handling_triggers_follow_up_completion_request() {
        use crate::frontend::tui::completion::{Completer, CompletionWorker};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        let mut completer = Completer::new();
        completer.add_tier(vec![Box::new(StubProvider {
            mappings: vec![
                ("src/f", vec!["src/frontend/"]),
                ("src/frontend/", vec!["src/frontend/tui/"]),
            ],
        })]);
        let (worker, mut rx) = CompletionWorker::spawn(completer);
        app.set_completion_worker(worker);

        for ch in "src/f".chars() {
            app.handle_input_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }

        let initial = recv_matching_generation(&mut rx, app.completion_generation()).await;
        app.apply_completion_result(initial);
        assert_eq!(app.input.suggestion(), Some("rontend/"));

        let gen_before = app.completion_generation();
        app.handle_input_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert_eq!(app.input.text(), "src/frontend/");
        assert!(app.completion_generation() > gen_before);

        let follow_up = recv_matching_generation(&mut rx, app.completion_generation()).await;
        assert_eq!(follow_up.generation, app.completion_generation());
        assert_eq!(follow_up.suggestion, Some("tui/".to_string()));
    }

    #[test]
    fn terminal_status_maps_all_app_state_variants() {
        use crate::frontend::tui::terminal_status::{BlockedKind, TerminalStatus};

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        app.set_state(AppState::SessionPicker);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        app.set_state(AppState::TasksPicker);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        app.set_state(AppState::Streaming);
        assert_eq!(app.terminal_status(), TerminalStatus::Working);

        app.set_state(AppState::Compacting);
        assert_eq!(app.terminal_status(), TerminalStatus::Working);

        app.set_state(AppState::RunningBash);
        assert_eq!(app.terminal_status(), TerminalStatus::Working);

        app.set_state(AppState::ToolConfirmation {
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            index: 0,
        });
        assert_eq!(
            app.terminal_status(),
            TerminalStatus::Blocked {
                kind: BlockedKind::Permission,
                msg: Some("Approve bash".to_string()),
            }
        );
    }

    #[test]
    fn terminal_status_error_set_on_agent_error_and_cleared_on_input_key() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);

        handle_agent_event(
            &mut app,
            AgentEvent::Error("backend failed".to_string()),
            None,
        )
        .expect("error event must succeed");
        assert_eq!(app.state, AppState::Input);
        assert_eq!(
            app.terminal_status(),
            TerminalStatus::Error {
                msg: Some("backend failed".to_string()),
            }
        );

        app.handle_input_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
    }

    #[test]
    fn terminal_status_error_cleared_on_paste_in_input_state() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);

        handle_agent_event(
            &mut app,
            AgentEvent::Error("connection reset".to_string()),
            None,
        )
        .expect("error event must succeed");
        assert_eq!(
            app.terminal_status(),
            TerminalStatus::Error {
                msg: Some("connection reset".to_string()),
            }
        );

        app.handle_paste("pasted text");
        assert_eq!(app.input.text(), "pasted text");
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
    }

    #[test]
    fn terminal_status_error_preserved_while_scrolling_conversation_and_cleared_on_input() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = app_with_content(10);
        app.set_state(AppState::Streaming);

        handle_agent_event(
            &mut app,
            AgentEvent::Error("rate limited".to_string()),
            None,
        )
        .expect("error event must succeed");
        let expected_error = TerminalStatus::Error {
            msg: Some("rate limited".to_string()),
        };
        assert_eq!(app.terminal_status(), expected_error);

        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(app.terminal_status(), expected_error);

        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(app.terminal_status(), expected_error);

        app.handle_input_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE));
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
    }

    #[test]
    fn terminal_status_error_cleared_by_set_state_and_reset_for_session_switch() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        handle_agent_event(&mut app, AgentEvent::Error("err 1".to_string()), None)
            .expect("error event 1");
        app.set_state(AppState::Streaming);
        assert_eq!(app.terminal_status(), TerminalStatus::Working);
        app.set_state(AppState::Input);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        handle_agent_event(&mut app, AgentEvent::Error("err 2".to_string()), None)
            .expect("error event 2");
        app.set_state(AppState::SessionPicker);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
        app.set_state(AppState::Input);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        handle_agent_event(&mut app, AgentEvent::Error("err 3".to_string()), None)
            .expect("error event 3");
        app.reset_for_session_switch();
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
    }

    #[test]
    fn terminal_status_stays_working_on_retrying_during_streaming() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));
        app.set_state(AppState::Streaming);

        handle_agent_event(
            &mut app,
            AgentEvent::Retrying("HTTP 429, retrying...".to_string()),
            None,
        )
        .expect("retrying event must succeed");
        assert_eq!(app.terminal_status(), TerminalStatus::Working);
    }

    #[test]
    fn terminal_status_transitions_on_turn_and_bash_end_events() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        app.set_state(AppState::Streaming);
        handle_agent_event(
            &mut app,
            AgentEvent::ResponseComplete("done".to_string()),
            None,
        )
        .expect("response complete");
        assert_eq!(app.terminal_status(), TerminalStatus::Done);

        app.set_state(AppState::Streaming);
        handle_agent_event(
            &mut app,
            AgentEvent::Interrupted {
                partial_text: "partial".to_string(),
            },
            None,
        )
        .expect("interrupted");
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        app.set_state(AppState::RunningBash);
        handle_agent_event(
            &mut app,
            AgentEvent::BashCommandComplete { is_error: false },
            None,
        )
        .expect("bash command complete ok");
        assert_eq!(app.terminal_status(), TerminalStatus::Done);

        app.set_state(AppState::RunningBash);
        handle_agent_event(
            &mut app,
            AgentEvent::BashCommandComplete { is_error: true },
            None,
        )
        .expect("bash command complete error");
        assert_eq!(app.terminal_status(), TerminalStatus::Error { msg: None });

        app.set_state(AppState::RunningBash);
        assert_eq!(
            app.application_command(&KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        handle_agent_event(
            &mut app,
            AgentEvent::BashCommandComplete { is_error: true },
            None,
        )
        .expect("bash command complete after esc");
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        app.set_state(AppState::RunningBash);
        handle_agent_event(
            &mut app,
            AgentEvent::Error("persist failed".to_string()),
            None,
        )
        .expect("error event");
        let expected_error = TerminalStatus::Error {
            msg: Some("persist failed".to_string()),
        };
        assert_eq!(app.terminal_status(), expected_error);
        handle_agent_event(
            &mut app,
            AgentEvent::BashCommandComplete { is_error: false },
            None,
        )
        .expect("late bash command complete ok");
        assert_eq!(app.terminal_status(), expected_error);

        app.set_state(AppState::RunningBash);
        handle_agent_event(
            &mut app,
            AgentEvent::Error("persist failed".to_string()),
            None,
        )
        .expect("error event 2");
        handle_agent_event(
            &mut app,
            AgentEvent::BashCommandComplete { is_error: true },
            None,
        )
        .expect("late bash command complete error");
        assert_eq!(app.terminal_status(), expected_error);
    }

    #[tokio::test]
    async fn compaction_complete_transitions_terminal_status() {
        use crate::agent::Agent;
        use crate::backend::LlmBackend;
        use crate::frontend::tui::terminal_status::TerminalStatus;
        use crate::types::*;
        use async_trait::async_trait;
        use std::sync::Arc;

        struct StubBackend;

        #[async_trait]
        impl LlmBackend for StubBackend {
            async fn send_message(
                &self,
                _messages: &[Message],
                _config: &RequestConfig,
            ) -> anyhow::Result<BoxStream<anyhow::Result<StreamEvent>>> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        let dir = tempfile::TempDir::new().expect("temp dir");
        let session = Arc::new(tokio::sync::Mutex::new(
            crate::session::Session::new(None, dir.path().to_path_buf())
                .await
                .expect("test session"),
        ));
        let agent = Arc::new(
            Agent::new(
                Box::new(StubBackend),
                RequestConfig {
                    model: "test".to_string(),
                    max_tokens: 1024,
                    ..Default::default()
                },
                session.clone(),
            )
            .await,
        );
        let mut app = App::new(agent.tools());

        app.set_state(AppState::Compacting);
        handle_compaction_complete(&mut app, &agent, "compacted", false).await;
        assert_eq!(app.state, AppState::Input);
        assert_eq!(app.terminal_status(), TerminalStatus::Done);

        app.set_state(AppState::Compacting);
        handle_compaction_complete(&mut app, &agent, "compaction failed", true).await;
        assert_eq!(app.state, AppState::Input);
        assert_eq!(
            app.terminal_status(),
            TerminalStatus::Error {
                msg: Some("compaction failed".to_string()),
            }
        );

        session
            .lock()
            .await
            .conn
            .execute("DROP TABLE conversation", ())
            .await
            .expect("drop conversation table");
        app.set_state(AppState::Compacting);
        handle_compaction_complete(&mut app, &agent, "compacted", false).await;
        assert_eq!(app.state, AppState::Input);
        match app.terminal_status() {
            TerminalStatus::Error { msg: Some(ref m) } => {
                assert!(
                    m.contains("Failed to reload history after compaction"),
                    "expected reload failure message, got: {m}"
                );
            }
            other => panic!("expected TerminalStatus::Error with reload failure, got {other:?}"),
        }
    }

    #[test]
    fn terminal_status_done_preserved_while_scrolling_and_cleared_on_interaction() {
        use crate::frontend::tui::terminal_status::TerminalStatus;

        let mut app = app_with_content(10);
        let enter_done = |app: &mut App| {
            app.set_state(AppState::Streaming);
            handle_agent_event(app, AgentEvent::ResponseComplete("done".to_string()), None)
                .expect("response complete");
            assert_eq!(app.terminal_status(), TerminalStatus::Done);
        };

        enter_done(&mut app);

        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('g'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('g'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT)),
            KeyDisposition::Consumed
        );
        assert_eq!(app.terminal_status(), TerminalStatus::Done);

        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL)),
            KeyDisposition::Consumed
        );
        assert_eq!(
            app.focus_command(&KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE)),
            KeyDisposition::Consumed
        );
        assert_eq!(app.terminal_status(), TerminalStatus::Done);

        app.handle_input_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        enter_done(&mut app);
        app.handle_paste("hello");
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        enter_done(&mut app);
        app.set_state(AppState::SessionPicker);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
        app.set_state(AppState::Input);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        enter_done(&mut app);
        app.set_state(AppState::Streaming);
        assert_eq!(app.terminal_status(), TerminalStatus::Working);
        app.set_state(AppState::Input);
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);

        enter_done(&mut app);
        app.reset_for_session_switch();
        assert_eq!(app.terminal_status(), TerminalStatus::Idle);
    }

    #[test]
    fn terminal_title_derives_basename_without_absolute_paths() {
        let mut app = App::new(std::sync::Arc::new(crate::tools::ToolRegistry::new()));

        app.working_dir = std::path::PathBuf::from("/Users/dev/illustrious-manager");
        assert_eq!(app.terminal_title(), "im · illustrious-manager");

        app.working_dir = std::path::PathBuf::from("/Users/dev/illustrious-manager/");
        assert_eq!(app.terminal_title(), "im · illustrious-manager");

        app.working_dir = std::path::PathBuf::from("/");
        assert_eq!(app.terminal_title(), "im · /");

        app.working_dir = std::path::PathBuf::new();
        assert_eq!(app.terminal_title(), "im");

        app.working_dir = std::path::PathBuf::from(".");
        assert_eq!(app.terminal_title(), "im");
    }

    #[test]
    fn finalize_terminal_status_clears_reporter_on_ok_and_err_preserving_result() {
        use crate::frontend::tui::terminal_status::{TerminalStatus, TerminalStatusReporter};

        let mut reporter = TerminalStatusReporter::with_enabled(true);
        let mut writer = Vec::new();
        reporter
            .report(
                &TerminalStatus::Working,
                Some("im · illustrious-manager"),
                &mut writer,
            )
            .expect("report working");
        assert!(reporter.is_active());

        let ok_result = finalize_terminal_status(&mut reporter, &mut writer, Ok(()));
        assert!(ok_result.is_ok());
        assert!(!reporter.is_active());

        reporter
            .report(
                &TerminalStatus::Working,
                Some("im · illustrious-manager"),
                &mut writer,
            )
            .expect("report working before error exit");
        assert!(reporter.is_active());

        let err_result = finalize_terminal_status(
            &mut reporter,
            &mut writer,
            Err(anyhow::anyhow!("run loop failed")),
        );
        let err = err_result.expect_err("original error must be preserved");
        assert!(
            err.to_string().contains("run loop failed"),
            "unexpected error message: {err}"
        );
        assert!(!reporter.is_active());
    }
}
