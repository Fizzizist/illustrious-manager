// Core types for illustrious-manager

use futures::Stream;
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Commands allowed in chat mode's restricted bash.
pub const CHAT_MODE_READ_ONLY_BASH_COMMANDS: &[&str] =
    &["cat", "ls", "grep", "find", "head", "tail", "wc", "tree"];

/// Definition of a tool for discovery/registration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
}

/// Role in a conversation
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// Thinking mode for extended thinking requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThinkingMode {
    Budget { tokens: u32 },
    Adaptive,
}

/// Controls whether the API emits thinking content in the response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingDisplay {
    Summarized,
    Omitted,
}

/// Thinking configuration for requests that support extended thinking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThinkingConfig {
    pub mode: ThinkingMode,
    #[serde(default = "default_thinking_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub display: Option<ThinkingDisplay>,
}

fn default_thinking_enabled() -> bool {
    true
}

impl Default for ThinkingConfig {
    fn default() -> Self {
        Self {
            mode: ThinkingMode::Adaptive,
            enabled: true,
            display: None,
        }
    }
}

/// A content block within a message
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentBlock {
    Text(String),
    Image {
        media_type: String,
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
        /// Opaque provider signature (Gemini `thoughtSignature`) that must be echoed back.
        signature: Option<String>,
    },
    ToolResult {
        tool_use_id: String,
        content: Vec<ContentBlock>,
        is_error: bool,
    },
    Thinking {
        text: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
}

impl ContentBlock {
    /// Display placeholder for image blocks
    pub fn image_placeholder(media_type: &str) -> String {
        format!("[image: {media_type}]")
    }
}

/// Helper for serializing `ContentBlock::Image` in the session storage format:
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ImageSource {
    #[serde(rename = "type")]
    source_type: String,
    media_type: String,
    data: String,
}

impl Serialize for ContentBlock {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            ContentBlock::Text(s) => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "text")?;
                map.serialize_entry("text", s)?;
                map.end()
            }
            ContentBlock::Image { media_type, data } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "image")?;
                map.serialize_entry(
                    "source",
                    &ImageSource {
                        source_type: "base64".to_string(),
                        media_type: media_type.clone(),
                        data: data.clone(),
                    },
                )?;
                map.end()
            }
            ContentBlock::ToolUse {
                id,
                name,
                input,
                signature,
            } => {
                use serde::ser::SerializeMap;
                let mut map =
                    serializer.serialize_map(Some(4 + usize::from(signature.is_some())))?;
                map.serialize_entry("type", "tool_use")?;
                map.serialize_entry("id", id)?;
                map.serialize_entry("name", name)?;
                map.serialize_entry("input", input)?;
                if let Some(signature) = signature {
                    map.serialize_entry("signature", signature)?;
                }
                map.end()
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(3))?;
                map.serialize_entry("type", "tool_result")?;
                map.serialize_entry("tool_use_id", tool_use_id)?;
                map.serialize_entry("content", content)?;
                map.serialize_entry("is_error", is_error)?;
                map.end()
            }
            ContentBlock::Thinking { text, signature } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(3))?;
                map.serialize_entry("type", "thinking")?;
                map.serialize_entry("thinking", text)?;
                map.serialize_entry("signature", signature)?;
                map.end()
            }
            ContentBlock::RedactedThinking { data } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "redacted_thinking")?;
                map.serialize_entry("data", data)?;
                map.end()
            }
        }
    }
}

/// Intermediate type for deserializing `ToolResult.content`
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
enum ToolResultContent {
    Blocks(Vec<ContentBlock>),
    Legacy(String),
}

impl ToolResultContent {
    fn into_blocks(self) -> Vec<ContentBlock> {
        match self {
            ToolResultContent::Blocks(blocks) => blocks,
            ToolResultContent::Legacy(s) => vec![ContentBlock::Text(s)],
        }
    }
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::{self, MapAccess, Visitor};
        use std::fmt;

        struct ContentBlockVisitor;

        impl<'de> Visitor<'de> for ContentBlockVisitor {
            type Value = ContentBlock;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a string (text block) or an object (tool_use or tool_result)")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ContentBlock::Text(value.to_string()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ContentBlock::Text(value))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut type_field: Option<String> = None;
                let mut id = None;
                let mut name = None;
                let mut input = None;
                let mut tool_use_id = None;
                let mut content: Option<ToolResultContent> = None;
                let mut is_error = None;
                let mut text = None;
                let mut signature: Option<String> = None;
                let mut data = None;
                let mut image_source: Option<ImageSource> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => {
                            type_field = Some(map.next_value()?);
                        }
                        "text" => {
                            text = Some(map.next_value()?);
                        }
                        "thinking" => {
                            text = Some(map.next_value()?);
                        }
                        "id" => {
                            id = Some(map.next_value()?);
                        }
                        "name" => {
                            name = Some(map.next_value()?);
                        }
                        "input" => {
                            input = Some(map.next_value()?);
                        }
                        "tool_use_id" => {
                            tool_use_id = Some(map.next_value()?);
                        }
                        "content" => {
                            content = Some(map.next_value()?);
                        }
                        "is_error" => {
                            is_error = Some(map.next_value()?);
                        }
                        "signature" => {
                            signature = Some(map.next_value()?);
                        }
                        "data" => {
                            data = Some(map.next_value()?);
                        }
                        "source" => {
                            image_source = Some(map.next_value()?);
                        }
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }

                match type_field.as_deref() {
                    Some("text") => Ok(ContentBlock::Text(
                        text.ok_or_else(|| de::Error::missing_field("text"))?,
                    )),
                    Some("image") => {
                        let source =
                            image_source.ok_or_else(|| de::Error::missing_field("source"))?;
                        Ok(ContentBlock::Image {
                            media_type: source.media_type,
                            data: source.data,
                        })
                    }
                    Some("tool_use") => Ok(ContentBlock::ToolUse {
                        id: id.ok_or_else(|| de::Error::missing_field("id"))?,
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        input: input.ok_or_else(|| de::Error::missing_field("input"))?,
                        signature,
                    }),
                    Some("tool_result") => Ok(ContentBlock::ToolResult {
                        tool_use_id: tool_use_id
                            .ok_or_else(|| de::Error::missing_field("tool_use_id"))?,
                        content: content
                            .ok_or_else(|| de::Error::missing_field("content"))?
                            .into_blocks(),
                        is_error: is_error.ok_or_else(|| de::Error::missing_field("is_error"))?,
                    }),
                    Some("thinking") => Ok(ContentBlock::Thinking {
                        text: text.ok_or_else(|| de::Error::missing_field("thinking"))?,
                        signature: signature
                            .ok_or_else(|| de::Error::missing_field("signature"))?,
                    }),
                    Some("redacted_thinking") => Ok(ContentBlock::RedactedThinking {
                        data: data.ok_or_else(|| de::Error::missing_field("data"))?,
                    }),
                    Some(other) => Err(de::Error::unknown_variant(
                        other,
                        &[
                            "text",
                            "image",
                            "tool_use",
                            "tool_result",
                            "thinking",
                            "redacted_thinking",
                        ],
                    )),
                    None => Err(de::Error::missing_field("type")),
                }
            }
        }

        deserializer.deserialize_any(ContentBlockVisitor)
    }
}

/// A message in the conversation
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
    #[serde(default = "default_created_at")]
    pub created_at: f64,
}

fn default_created_at() -> f64 {
    0.0
}

impl Message {
    pub fn text(role: Role, content: String) -> Self {
        Self {
            role,
            content: vec![ContentBlock::Text(content)],
            created_at: crate::timestamp::now_timestamp(),
        }
    }

    pub fn with_created_at(mut self, ts: f64) -> Self {
        self.created_at = ts;
        self
    }
}

/// Per-request configuration for LLM calls
#[derive(Debug, Clone, Default)]
pub struct RequestConfig {
    pub model: String,
    pub max_tokens: u32,
    pub tools: Vec<ToolDefinition>,
    pub thinking: Option<ThinkingConfig>,
    pub cancel_token: Option<tokio_util::sync::CancellationToken>,
    pub session_id: String,
}

/// Events emitted by the LLM backend during streaming
#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta(String),
    ThinkingDelta(String),
    /// Signature for the most recent thinking block, emitted at content_block_stop.
    /// Used by Anthropic to validate thinking blocks on subsequent turns.
    ThinkingSignature(String),
    ToolUseStart {
        id: String,
        name: String,
    },
    /// Signature for the most recent tool use, emitted right after `ToolUseStart`.
    ToolUseSignature(String),
    ToolUseDelta(String),
    ToolUseDone,
    /// Token usage and stop reason reported by the backend at the end of a response.
    Usage {
        input_tokens: u32,
        output_tokens: u32,
        stop_reason: String,
    },
    Done,
}

/// Events emitted by the Agent to frontends
#[derive(Debug, Clone)]
pub enum AgentEvent {
    TokenReceived(String),
    ThinkingReceived(String),
    ToolUseReceived {
        id: String,
        name: String,
        input: serde_json::Value,
        /// 1-based index within the current assistant turn; resets each turn.
        index: usize,
    },
    ToolResult {
        name: String,
        content: String,
        is_error: bool,
        /// 1-based index matching the corresponding `ToolUseReceived`.
        index: usize,
    },
    ToolConfirmationRequired {
        id: String,
        name: String,
        input: serde_json::Value,
        /// 1-based index within the current assistant turn.
        index: usize,
    },
    ResponseComplete(String),
    Error(String),
    Retrying(String),
    Usage {
        input_tokens: u32,
        output_tokens: u32,
        stop_reason: String,
    },
    SubAgentUsage {
        input_tokens: u32,
        output_tokens: u32,
        role: String,
    },
    Interrupted {
        partial_text: String,
    },
    /// A diagnostic warning from the agent, written to the debug log when
    /// `--debug` is active. Not displayed in the conversation UI.
    Warn(String),
    /// Emitted when a `/compact` operation finishes. Carries the summary text
    /// on success, or an error message on failure.
    CompactionComplete {
        summary: String,
        is_error: bool,
    },
    /// Emitted when a bash command finishes, carrying success/failure status.
    BashCommandComplete {
        is_error: bool,
    },
    /// Emitted when auto-compaction is triggered because `input_tokens` exceeded
    /// the configured `max_context_window_len` threshold.
    AutoCompactTriggered {
        current_tokens: u32,
        threshold: u32,
    },
}

/// A pinned, boxed stream type alias for convenience
pub type BoxStream<T> = Pin<Box<dyn Stream<Item = T> + Send>>;

/// Response from frontend to agent when confirmation is required
#[derive(Debug, Clone, PartialEq)]
pub enum ConfirmationResponse {
    Approved,
    Rejected,
}

/// Runtime toggle for chat mode, which restricts the agent to read-only operations.
#[derive(Debug)]
pub struct ChatMode {
    inner: Arc<AtomicBool>,
}

impl ChatMode {
    pub fn new(on: bool) -> Self {
        Self {
            inner: Arc::new(AtomicBool::new(on)),
        }
    }

    pub fn is_on(&self) -> bool {
        self.inner.load(Ordering::SeqCst)
    }

    pub fn set(&self, on: bool) {
        self.inner.store(on, Ordering::SeqCst);
    }

    pub fn toggle(&self) -> bool {
        let new = !self.is_on();
        self.set(new);
        new
    }
}

impl Clone for ChatMode {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Default for ChatMode {
    fn default() -> Self {
        Self::new(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_serializes_as_lowercase() {
        let user_role = Role::User;
        let assistant_role = Role::Assistant;

        let user_json =
            serde_json::to_string(&user_role).expect("Role::User should serialize to JSON");
        let assistant_json = serde_json::to_string(&assistant_role)
            .expect("Role::Assistant should serialize to JSON");

        assert_eq!(user_json, r#""user""#);
        assert_eq!(assistant_json, r#""assistant""#);
    }

    #[test]
    fn role_deserializes_from_lowercase() {
        let user_json = r#""user""#;
        let assistant_json = r#""assistant""#;

        let user_role: Role =
            serde_json::from_str(user_json).expect("'user' should deserialize to Role::User");
        let assistant_role: Role = serde_json::from_str(assistant_json)
            .expect("'assistant' should deserialize to Role::Assistant");

        assert_eq!(user_role, Role::User);
        assert_eq!(assistant_role, Role::Assistant);
    }

    #[test]
    fn message_roundtrips_through_serde() {
        let original = Message {
            role: Role::User,
            content: vec![ContentBlock::Text("Hello, world!".to_string())],
            created_at: 0.0,
        };

        let json = serde_json::to_string(&original).expect("Message should serialize to JSON");
        let deserialized: Message =
            serde_json::from_str(&json).expect("JSON should deserialize back to Message");

        assert_eq!(deserialized, original);
        assert_eq!(
            deserialized.content,
            vec![ContentBlock::Text("Hello, world!".to_string())]
        );
        assert_eq!(deserialized.role, Role::User);
    }

    #[test]
    fn content_block_text_variant_creates_text_block() {
        let block = ContentBlock::Text("Hello".to_string());
        assert!(matches!(block, ContentBlock::Text(_)));
        if let ContentBlock::Text(text) = block {
            assert_eq!(text, "Hello");
        }
    }

    #[test]
    fn content_block_tool_use_variant_contains_id_name_and_input() {
        let input = serde_json::json!({"command": "ls"});
        let block = ContentBlock::ToolUse {
            id: "tool-123".to_string(),
            name: "bash".to_string(),
            input: input.clone(),
            signature: None,
        };
        assert!(matches!(block, ContentBlock::ToolUse { .. }));
        if let ContentBlock::ToolUse {
            id,
            name,
            input: block_input,
            ..
        } = block
        {
            assert_eq!(id, "tool-123");
            assert_eq!(name, "bash");
            assert_eq!(block_input, input);
        }
    }

    #[test]
    fn content_block_tool_result_variant_contains_tool_use_id_content_and_error_flag() {
        let block = ContentBlock::ToolResult {
            tool_use_id: "tool-123".to_string(),
            content: vec![ContentBlock::Text("output".to_string())],
            is_error: false,
        };
        assert!(matches!(block, ContentBlock::ToolResult { .. }));
        if let ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } = block
        {
            assert_eq!(tool_use_id, "tool-123");
            assert_eq!(content, vec![ContentBlock::Text("output".to_string())]);
            assert!(!is_error);
        }
    }

    #[test]
    fn content_block_text_serializes_to_object() {
        let block = ContentBlock::Text("Hello".to_string());
        let json = serde_json::to_string(&block).expect("ContentBlock should serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("Should parse JSON");
        assert_eq!(parsed["type"], "text");
        assert_eq!(parsed["text"], "Hello");
    }

    #[test]
    fn content_block_text_deserializes_from_object() {
        let json = r#"{"type":"text","text":"Hello"}"#;
        let block: ContentBlock =
            serde_json::from_str(json).expect("Should deserialize to ContentBlock::Text");
        assert!(matches!(block, ContentBlock::Text(_)));
        if let ContentBlock::Text(text) = block {
            assert_eq!(text, "Hello");
        }
    }

    #[test]
    fn content_block_text_produces_object_not_string_for_api_compatibility() {
        let block = ContentBlock::Text("hello".to_string());
        let value = serde_json::to_value(&block).expect("should serialize");
        assert!(
            value.is_object(),
            "ContentBlock::Text must serialize as an object, got: {}",
            value
        );
    }

    #[test]
    fn content_block_tool_use_serializes_to_object() {
        let block = ContentBlock::ToolUse {
            id: "tool-123".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            signature: None,
        };
        let json = serde_json::to_string(&block).expect("ContentBlock should serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("Should parse JSON");
        assert_eq!(parsed["type"], "tool_use");
        assert_eq!(parsed["id"], "tool-123");
        assert_eq!(parsed["name"], "bash");
        assert_eq!(parsed["input"], serde_json::json!({"command": "ls"}));
    }

    #[test]
    fn content_block_tool_result_serializes_to_object() {
        let block = ContentBlock::ToolResult {
            tool_use_id: "tool-123".to_string(),
            content: vec![ContentBlock::Text("output".to_string())],
            is_error: false,
        };
        let json = serde_json::to_string(&block).expect("ContentBlock should serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("Should parse JSON");
        assert_eq!(parsed["type"], "tool_result");
        assert_eq!(parsed["tool_use_id"], "tool-123");
        assert_eq!(parsed["content"][0]["type"], "text");
        assert_eq!(parsed["content"][0]["text"], "output");
        assert_eq!(parsed["is_error"], false);
    }

    #[test]
    fn message_text_convenience_constructor_creates_message_with_single_text_block() {
        let msg = Message::text(Role::User, "Hello".to_string());
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.content.len(), 1);
        assert!(matches!(msg.content[0], ContentBlock::Text(_)));
        if let ContentBlock::Text(text) = &msg.content[0] {
            assert_eq!(text, "Hello");
        }
    }

    #[test]
    fn message_text_stamps_current_timestamp() {
        let before = crate::timestamp::now_timestamp();
        let msg = Message::text(Role::User, "Hello".to_string());
        let after = crate::timestamp::now_timestamp();
        assert!(
            msg.created_at > 0.0,
            "expected positive created_at, got {}",
            msg.created_at
        );
        assert!(
            before <= msg.created_at && msg.created_at <= after,
            "expected created_at {} within [{}, {}]",
            msg.created_at,
            before,
            after
        );
    }

    #[test]
    fn message_with_created_at_overrides_default() {
        let msg = Message::text(Role::User, "Hello".to_string()).with_created_at(1704348000.0);
        assert_eq!(msg.created_at, 1704348000.0);
    }

    #[test]
    fn message_serde_roundtrips_created_at() {
        let msg = Message {
            role: Role::User,
            content: vec![ContentBlock::Text("hello".to_string())],
            created_at: 1704348000.0,
        };
        let json = serde_json::to_string(&msg).expect("serialize");
        let deserialized: Message = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(deserialized.created_at, 1704348000.0);
    }

    #[test]
    fn message_deserializes_without_created_at_defaulting_to_zero() {
        let json = r#"{"role":"user","content":[{"type":"text","text":"hello"}]}"#;
        let msg: Message = serde_json::from_str(json).expect("deserialize");
        assert_eq!(msg.created_at, 0.0);
    }

    #[test]
    fn message_with_multiple_content_blocks_serializes_correctly() {
        let msg = Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Text("Thinking...".to_string()),
                ContentBlock::ToolUse {
                    id: "tool-1".to_string(),
                    name: "bash".to_string(),
                    input: serde_json::json!({"command": "ls"}),
                    signature: None,
                },
            ],
            created_at: 0.0,
        };
        let json = serde_json::to_string(&msg).expect("Message should serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("Should parse JSON");
        assert_eq!(parsed["role"], "assistant");
        assert_eq!(
            parsed["content"].as_array().expect("content array").len(),
            2
        );
        assert_eq!(parsed["content"][0]["type"], "text");
        assert_eq!(parsed["content"][0]["text"], "Thinking...");
        assert_eq!(parsed["content"][1]["type"], "tool_use");
    }

    #[test]
    fn stream_event_tool_use_start_variant_contains_id_and_name() {
        let event = StreamEvent::ToolUseStart {
            id: "tool-123".to_string(),
            name: "bash".to_string(),
        };
        assert!(matches!(event, StreamEvent::ToolUseStart { .. }));
        if let StreamEvent::ToolUseStart { id, name } = event {
            assert_eq!(id, "tool-123");
            assert_eq!(name, "bash");
        }
    }

    #[test]
    fn stream_event_tool_use_delta_variant_contains_string_delta() {
        let event = StreamEvent::ToolUseDelta("{".to_string());
        assert!(matches!(event, StreamEvent::ToolUseDelta(_)));
        if let StreamEvent::ToolUseDelta(delta) = event {
            assert_eq!(delta, "{");
        }
    }

    #[test]
    fn stream_event_tool_use_done_variant_exists() {
        let event = StreamEvent::ToolUseDone;
        assert!(matches!(event, StreamEvent::ToolUseDone));
    }

    #[test]
    fn agent_event_tool_use_received_variant_contains_id_name_and_input() {
        let input = serde_json::json!({"command": "ls"});
        let event = AgentEvent::ToolUseReceived {
            id: "tool-123".to_string(),
            name: "bash".to_string(),
            input: input.clone(),
            index: 1,
        };
        assert!(matches!(event, AgentEvent::ToolUseReceived { .. }));
        if let AgentEvent::ToolUseReceived {
            id,
            name,
            input: event_input,
            index,
        } = event
        {
            assert_eq!(id, "tool-123");
            assert_eq!(name, "bash");
            assert_eq!(event_input, input);
            assert_eq!(index, 1);
        }
    }

    #[test]
    fn agent_event_tool_result_variant_contains_name_content_and_error_flag() {
        let event = AgentEvent::ToolResult {
            name: "bash".to_string(),
            content: "file1.txt".to_string(),
            is_error: false,
            index: 1,
        };
        assert!(matches!(event, AgentEvent::ToolResult { .. }));
        if let AgentEvent::ToolResult {
            name,
            content,
            is_error,
            index,
        } = event
        {
            assert_eq!(name, "bash");
            assert_eq!(content, "file1.txt");
            assert!(!is_error);
            assert_eq!(index, 1);
        }
    }

    #[test]
    fn agent_event_tool_confirmation_required_variant_contains_id_name_and_input() {
        let input = serde_json::json!({"command": "rm -rf /"});
        let event = AgentEvent::ToolConfirmationRequired {
            id: "tool-123".to_string(),
            name: "bash".to_string(),
            input: input.clone(),
            index: 1,
        };
        assert!(matches!(event, AgentEvent::ToolConfirmationRequired { .. }));
        if let AgentEvent::ToolConfirmationRequired {
            id,
            name,
            input: event_input,
            index,
        } = event
        {
            assert_eq!(id, "tool-123");
            assert_eq!(name, "bash");
            assert_eq!(event_input, input);
            assert_eq!(index, 1);
        }
    }

    #[test]
    fn tool_use_signature_roundtrips_through_serde() {
        let original = ContentBlock::ToolUse {
            id: "call_1".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({"command": "ls"}),
            signature: Some("CiQB+/sig==".to_string()),
        };
        let value = serde_json::to_value(&original).expect("serialize");
        assert_eq!(value["signature"], "CiQB+/sig==");
        let deserialized: ContentBlock = serde_json::from_value(value).expect("deserialize");
        assert_eq!(original, deserialized);
    }

    #[test]
    fn tool_use_without_signature_keeps_legacy_json_shape() {
        let unsigned = ContentBlock::ToolUse {
            id: "t1".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({}),
            signature: None,
        };
        let value = serde_json::to_value(&unsigned).expect("serialize");
        assert!(
            value.get("signature").is_none(),
            "unsigned tool_use must not carry a signature key; got {value}"
        );

        let legacy = r#"{"type":"tool_use","id":"t1","name":"bash","input":{}}"#;
        let signed = r#"{"type":"tool_use","id":"t2","name":"bash","input":{},"signature":"s"}"#;
        let legacy_block: ContentBlock = serde_json::from_str(legacy).expect("legacy");
        let signed_block: ContentBlock = serde_json::from_str(signed).expect("signed");
        assert!(matches!(
            legacy_block,
            ContentBlock::ToolUse {
                signature: None,
                ..
            }
        ));
        assert!(
            matches!(signed_block, ContentBlock::ToolUse { signature: Some(ref s), .. } if s == "s")
        );
    }

    // ── Thinking types ────────────────────────────────────────────────────

    #[test]
    fn thinking_content_block_roundtrips_through_serde() {
        let original = ContentBlock::Thinking {
            text: "I need to reason about this carefully.".to_string(),
            signature: "sig_abc123".to_string(),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let deserialized: ContentBlock = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original, deserialized);
    }

    #[test]
    fn redacted_thinking_content_block_roundtrips_through_serde() {
        let original = ContentBlock::RedactedThinking {
            data: "encrypted_blob_data".to_string(),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let deserialized: ContentBlock = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original, deserialized);
    }

    #[test]
    fn thinking_serializes_to_storage_format() {
        let block = ContentBlock::Thinking {
            text: "reasoning text".to_string(),
            signature: "sig123".to_string(),
        };
        let json = serde_json::to_string(&block).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed["type"], "thinking");
        assert_eq!(parsed["thinking"], "reasoning text");
        assert_eq!(parsed["signature"], "sig123");
    }

    #[test]
    fn redacted_thinking_serializes_to_storage_format() {
        let block = ContentBlock::RedactedThinking {
            data: "encrypted".to_string(),
        };
        let json = serde_json::to_string(&block).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed["type"], "redacted_thinking");
        assert_eq!(parsed["data"], "encrypted");
    }

    #[test]
    fn thinking_deserializes_from_storage_json() {
        let json = r#"{"type":"thinking","thinking":"reasoning text","signature":"sig123"}"#;
        let block: ContentBlock = serde_json::from_str(json).expect("deserialize");
        match block {
            ContentBlock::Thinking { text, signature } => {
                assert_eq!(text, "reasoning text");
                assert_eq!(signature, "sig123");
            }
            other => panic!("expected Thinking block, got: {other:?}"),
        }
    }

    #[test]
    fn redacted_thinking_deserializes_from_storage_json() {
        let json = r#"{"type":"redacted_thinking","data":"encrypted"}"#;
        let block: ContentBlock = serde_json::from_str(json).expect("deserialize");
        match block {
            ContentBlock::RedactedThinking { data } => {
                assert_eq!(data, "encrypted");
            }
            other => panic!("expected RedactedThinking block, got: {other:?}"),
        }
    }

    #[test]
    fn thinking_mode_budget_serializes_correctly() {
        let mode = ThinkingMode::Budget { tokens: 4096 };
        let json = serde_json::to_string(&mode).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed["type"], "budget");
        assert_eq!(parsed["tokens"], 4096);
    }

    #[test]
    fn thinking_mode_adaptive_serializes_correctly() {
        let mode = ThinkingMode::Adaptive;
        let json = serde_json::to_string(&mode).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed["type"], "adaptive");
    }

    #[test]
    fn thinking_config_defaults_are_correct() {
        let config = ThinkingConfig::default();
        assert!(config.enabled);
        assert_eq!(config.mode, ThinkingMode::Adaptive);
        assert!(config.display.is_none());
    }

    #[test]
    fn message_with_thinking_blocks_roundtrips() {
        let msg = Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thinking {
                    text: "deep reasoning here".to_string(),
                    signature: "sig_xyz".to_string(),
                },
                ContentBlock::Text("Here is my answer.".to_string()),
            ],
            created_at: 0.0,
        };
        let json = serde_json::to_string(&msg).expect("serialize");
        let deserialized: Message = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(msg, deserialized);
    }

    #[test]
    fn backward_compat_old_session_without_thinking() {
        let json = r#"{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hello world"},
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls"}},
                {"type": "tool_result", "tool_use_id": "t1", "content": "output", "is_error": false}
            ]
        }"#;
        let msg: Message = serde_json::from_str(json).expect("should deserialize old format");
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.content.len(), 3);
        assert!(matches!(&msg.content[0], ContentBlock::Text(_)));
        assert!(matches!(&msg.content[1], ContentBlock::ToolUse { .. }));
        assert!(matches!(&msg.content[2], ContentBlock::ToolResult { .. }));
    }

    #[test]
    fn legacy_string_tool_result_content_deserializes_to_text_block() {
        let json = r#"{
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": "legacy string output",
            "is_error": false
        }"#;
        let block: ContentBlock =
            serde_json::from_str(json).expect("should deserialize legacy string content");
        match &block {
            ContentBlock::ToolResult { content, .. } => {
                assert_eq!(
                    content,
                    &vec![ContentBlock::Text("legacy string output".to_string())]
                );
            }
            _ => panic!("expected ToolResult"),
        }
    }

    #[test]
    fn array_tool_result_content_roundtrips_through_serde() {
        let block = ContentBlock::ToolResult {
            tool_use_id: "t2".to_string(),
            content: vec![
                ContentBlock::Image {
                    media_type: "image/png".to_string(),
                    data: "iVBOR".to_string(),
                },
                ContentBlock::Text("companion text".to_string()),
            ],
            is_error: false,
        };
        let json = serde_json::to_string(&block).expect("serialize");
        let deserialized: ContentBlock = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(block, deserialized);
    }

    #[test]
    fn image_content_block_roundtrips_through_serde() {
        let original = ContentBlock::Image {
            media_type: "image/png".to_string(),
            data: "iVBORw0KGgo=".to_string(),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let deserialized: ContentBlock = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(original, deserialized);
    }

    #[test]
    fn image_serializes_to_storage_format() {
        let block = ContentBlock::Image {
            media_type: "image/jpeg".to_string(),
            data: "/9j/4AAQ".to_string(),
        };
        let json = serde_json::to_string(&block).expect("serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse");
        assert_eq!(parsed["type"], "image");
        assert_eq!(parsed["source"]["type"], "base64");
        assert_eq!(parsed["source"]["media_type"], "image/jpeg");
        assert_eq!(parsed["source"]["data"], "/9j/4AAQ");
    }

    #[test]
    fn image_deserializes_from_storage_json() {
        let json = r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBOR"}}"#;
        let block: ContentBlock = serde_json::from_str(json).expect("deserialize");
        match block {
            ContentBlock::Image { media_type, data } => {
                assert_eq!(media_type, "image/png");
                assert_eq!(data, "iVBOR");
            }
            other => panic!("expected Image block, got: {other:?}"),
        }
    }

    #[test]
    fn unknown_variant_list_includes_image() {
        let json = r#"{"type":"unknown_type","text":"x"}"#;
        let err = serde_json::from_str::<ContentBlock>(json).expect_err("should fail");
        let msg = err.to_string();
        assert!(
            msg.contains("image"),
            "unknown variant error should list 'image': {msg}"
        );
    }

    #[test]
    fn thinking_config_toml_roundtrip() {
        let config = ThinkingConfig {
            mode: ThinkingMode::Budget { tokens: 16384 },
            enabled: true,
            display: None,
        };
        let toml_str = toml::to_string(&config).expect("serialize to TOML");
        let deserialized: ThinkingConfig = toml::from_str(&toml_str).expect("parse from TOML");
        assert_eq!(config, deserialized);
    }

    #[test]
    fn thinking_config_with_display_toml_roundtrip() {
        let config = ThinkingConfig {
            mode: ThinkingMode::Adaptive,
            enabled: true,
            display: Some(ThinkingDisplay::Summarized),
        };
        let toml_str = toml::to_string(&config).expect("serialize to TOML");
        let deserialized: ThinkingConfig = toml::from_str(&toml_str).expect("parse from TOML");
        assert_eq!(config, deserialized);
        assert!(toml_str.contains("display = \"summarized\""));
    }

    #[test]
    fn stream_event_thinking_delta_contains_text() {
        let event = StreamEvent::ThinkingDelta("I am thinking...".to_string());
        assert!(matches!(event, StreamEvent::ThinkingDelta(_)));
        if let StreamEvent::ThinkingDelta(text) = event {
            assert_eq!(text, "I am thinking...");
        }
    }

    #[test]
    fn agent_event_thinking_received_contains_text() {
        let event = AgentEvent::ThinkingReceived("Let me reason about this.".to_string());
        assert!(matches!(event, AgentEvent::ThinkingReceived(_)));
        if let AgentEvent::ThinkingReceived(text) = event {
            assert_eq!(text, "Let me reason about this.");
        }
    }

    #[test]
    fn agent_event_retrying_contains_message() {
        let event = AgentEvent::Retrying("max tokens exceeded".to_string());
        assert!(matches!(event, AgentEvent::Retrying(_)));
        if let AgentEvent::Retrying(msg) = event {
            assert_eq!(msg, "max tokens exceeded");
        }
    }

    #[test]
    fn thinking_display_summarized_serializes_as_snake_case() {
        let json = serde_json::to_string(&ThinkingDisplay::Summarized).expect("serialize");
        assert_eq!(json, r#""summarized""#);
    }

    #[test]
    fn thinking_display_omitted_serializes_as_snake_case() {
        let json = serde_json::to_string(&ThinkingDisplay::Omitted).expect("serialize");
        assert_eq!(json, r#""omitted""#);
    }

    #[test]
    fn chat_mode_new_off() {
        let mode = ChatMode::new(false);
        assert!(!mode.is_on());
    }

    #[test]
    fn chat_mode_new_on() {
        let mode = ChatMode::new(true);
        assert!(mode.is_on());
    }

    #[test]
    fn chat_mode_set() {
        let mode = ChatMode::new(false);
        mode.set(true);
        assert!(mode.is_on());
        mode.set(false);
        assert!(!mode.is_on());
    }

    #[test]
    fn chat_mode_toggle() {
        let mode = ChatMode::new(false);
        let new = mode.toggle();
        assert!(new);
        assert!(mode.is_on());
        let new2 = mode.toggle();
        assert!(!new2);
        assert!(!mode.is_on());
    }

    #[test]
    fn chat_mode_clones_share_state() {
        let mode = ChatMode::new(false);
        let clone = mode.clone();
        mode.set(true);
        assert!(clone.is_on(), "clones should share the same AtomicBool");
    }

    #[test]
    fn chat_mode_default_is_off() {
        let mode = ChatMode::default();
        assert!(!mode.is_on());
    }
}
