use crate::mcp::{McpConnection, McpContent, McpToolSpec};
use crate::tools::{Tool, ToolError, ToolResult};
use crate::types::ContentBlock;
use async_trait::async_trait;
use serde_json::{Map, Value};
use std::sync::Arc;

pub struct McpTool {
    conn: Arc<dyn McpConnection>,
    raw_name: String,
    full_name: String,
    description: String,
    schema: Value,
}

impl McpTool {
    pub fn new(conn: Arc<dyn McpConnection>, spec: McpToolSpec) -> Self {
        let full_name = format!("mcp__{}__{}", conn.server_name(), spec.name);
        let description = spec.description.unwrap_or_default();
        let schema = normalize_schema(spec.input_schema);
        Self {
            conn,
            raw_name: spec.name,
            full_name,
            description,
            schema,
        }
    }
}

fn normalize_schema(schema: Value) -> Value {
    let mut map = match schema {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    if matches!(map.get("type"), None | Some(Value::Null)) {
        map.insert("type".to_string(), Value::String("object".to_string()));
    }
    if matches!(map.get("properties"), None | Some(Value::Null)) {
        map.insert("properties".to_string(), Value::Object(Map::new()));
    }
    Value::Object(map)
}

fn map_content(item: McpContent) -> ContentBlock {
    match item {
        McpContent::Text(s) => ContentBlock::Text(s),
        McpContent::Image { media_type, data } => ContentBlock::Image { media_type, data },
        McpContent::Resource {
            uri,
            text,
            mime_type,
        } => {
            let header = match mime_type {
                Some(mt) => format!("[resource: {uri} ({mt})]"),
                None => format!("[resource: {uri}]"),
            };
            let formatted = match text {
                Some(body) => format!("{header}\n{body}"),
                None => header,
            };
            ContentBlock::Text(formatted)
        }
        McpContent::Audio { mime_type } => ContentBlock::Text(format!("[audio: {mime_type}]")),
        McpContent::Other(s) => ContentBlock::Text(s),
    }
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> &str {
        &self.full_name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn input_schema(&self) -> &Value {
        &self.schema
    }

    fn is_write_tool(&self) -> bool {
        true
    }

    async fn execute(&self, input: Value) -> Result<ToolResult, ToolError> {
        let res = self
            .conn
            .call_tool(&self.raw_name, input)
            .await
            .map_err(|e| ToolError::Execution {
                tool_name: self.full_name.clone(),
                message: format!("{e:#}"),
            })?;

        let content = res.content.into_iter().map(map_content).collect();
        Ok(ToolResult {
            content,
            is_error: res.is_error,
            agent_events: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::{McpCallResult, McpConnection, McpContent, McpToolSpec};
    use crate::tools::{Tool, ToolError};
    use crate::types::ContentBlock;
    use async_trait::async_trait;
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex};

    struct FakeMcpConnection {
        server: String,
        next_result: Mutex<Option<anyhow::Result<McpCallResult>>>,
        recorded_calls: Mutex<Vec<(String, Value)>>,
    }

    impl FakeMcpConnection {
        fn returning_ok(server: &str, result: McpCallResult) -> Arc<Self> {
            Arc::new(Self {
                server: server.to_string(),
                next_result: Mutex::new(Some(Ok(result))),
                recorded_calls: Mutex::new(Vec::new()),
            })
        }

        fn returning_err(server: &str, err: anyhow::Error) -> Arc<Self> {
            Arc::new(Self {
                server: server.to_string(),
                next_result: Mutex::new(Some(Err(err))),
                recorded_calls: Mutex::new(Vec::new()),
            })
        }

        fn calls(&self) -> Vec<(String, Value)> {
            self.recorded_calls
                .lock()
                .expect("recorded_calls lock")
                .clone()
        }
    }

    #[async_trait]
    impl McpConnection for FakeMcpConnection {
        fn server_name(&self) -> &str {
            &self.server
        }

        async fn list_tools(&self) -> anyhow::Result<Vec<McpToolSpec>> {
            Ok(Vec::new())
        }

        async fn call_tool(&self, name: &str, arguments: Value) -> anyhow::Result<McpCallResult> {
            self.recorded_calls
                .lock()
                .expect("recorded_calls lock")
                .push((name.to_string(), arguments));
            self.next_result
                .lock()
                .expect("next_result lock")
                .take()
                .expect("fake result must be configured before call_tool")
        }

        async fn shutdown(&self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    fn make_spec(name: &str, description: Option<&str>, input_schema: Value) -> McpToolSpec {
        McpToolSpec {
            name: name.to_string(),
            description: description.map(str::to_string),
            input_schema,
        }
    }

    #[test]
    fn name_formats_as_mcp_server_tool_and_is_write_tool() {
        let conn = FakeMcpConnection::returning_ok(
            "github",
            McpCallResult {
                content: vec![],
                is_error: false,
            },
        );
        let tool = McpTool::new(
            conn,
            make_spec("create_issue", Some("Create a GitHub issue"), json!({})),
        );

        assert_eq!(tool.name(), "mcp__github__create_issue");
        assert!(tool.is_write_tool());
        assert_eq!(tool.description(), "Create a GitHub issue");
    }

    #[test]
    fn description_defaults_to_empty_string_when_none() {
        let conn = FakeMcpConnection::returning_ok(
            "fs",
            McpCallResult {
                content: vec![],
                is_error: false,
            },
        );
        let tool = McpTool::new(conn, make_spec("read_file", None, json!({})));

        assert_eq!(tool.name(), "mcp__fs__read_file");
        assert_eq!(tool.description(), "");
    }

    #[test]
    fn schema_normalization_fills_missing_type_and_properties() {
        let conn = FakeMcpConnection::returning_ok(
            "srv",
            McpCallResult {
                content: vec![],
                is_error: false,
            },
        );

        let empty_obj = McpTool::new(conn.clone(), make_spec("t1", None, json!({})));
        assert_eq!(
            empty_obj.input_schema(),
            &json!({"type": "object", "properties": {}})
        );

        let missing_props = McpTool::new(
            conn.clone(),
            make_spec("t2", None, json!({"type": "object"})),
        );
        assert_eq!(
            missing_props.input_schema(),
            &json!({"type": "object", "properties": {}})
        );

        let null_schema = McpTool::new(conn, make_spec("t3", None, Value::Null));
        assert_eq!(
            null_schema.input_schema(),
            &json!({"type": "object", "properties": {}})
        );
    }

    #[test]
    fn schema_normalization_preserves_existing_fields() {
        let conn = FakeMcpConnection::returning_ok(
            "srv",
            McpCallResult {
                content: vec![],
                is_error: false,
            },
        );
        let raw = json!({
            "type": "object",
            "description": "Issue parameters",
            "properties": {
                "title": { "type": "string" },
                "labels": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["title"],
            "additionalProperties": false
        });

        let tool = McpTool::new(conn, make_spec("create_issue", None, raw.clone()));
        assert_eq!(tool.input_schema(), &raw);
    }

    #[tokio::test]
    async fn execute_forwards_raw_name_and_maps_all_content_variants() {
        let conn = FakeMcpConnection::returning_ok(
            "github",
            McpCallResult {
                content: vec![
                    McpContent::Text("hello".to_string()),
                    McpContent::Image {
                        media_type: "image/png".to_string(),
                        data: "iVBORw0KGgo=".to_string(),
                    },
                    McpContent::Resource {
                        uri: "file:///tmp/notes.txt".to_string(),
                        text: Some("note body".to_string()),
                        mime_type: Some("text/plain".to_string()),
                    },
                    McpContent::Resource {
                        uri: "https://example.com/blob".to_string(),
                        text: None,
                        mime_type: None,
                    },
                    McpContent::Audio {
                        mime_type: "audio/wav".to_string(),
                    },
                    McpContent::Other("custom-content".to_string()),
                ],
                is_error: false,
            },
        );
        let tool = McpTool::new(conn.clone(), make_spec("get_item", None, json!({})));
        let args = json!({"id": 42});

        let result = tool
            .execute(args.clone())
            .await
            .expect("execute should succeed");

        assert_eq!(conn.calls(), vec![("get_item".to_string(), args)]);
        assert!(!result.is_error);
        assert_eq!(result.content.len(), 6);

        assert_eq!(result.content[0], ContentBlock::Text("hello".to_string()));
        assert_eq!(
            result.content[1],
            ContentBlock::Image {
                media_type: "image/png".to_string(),
                data: "iVBORw0KGgo=".to_string(),
            }
        );

        match &result.content[2] {
            ContentBlock::Text(s) => {
                assert!(s.contains("file:///tmp/notes.txt"), "missing uri in {s}");
                assert!(s.contains("note body"), "missing text in {s}");
                assert!(s.contains("text/plain"), "missing mime_type in {s}");
            }
            other => panic!("expected Text block for Resource, got {other:?}"),
        }

        match &result.content[3] {
            ContentBlock::Text(s) => {
                assert!(s.contains("https://example.com/blob"), "missing uri in {s}");
            }
            other => panic!("expected Text block for Resource without text, got {other:?}"),
        }

        match &result.content[4] {
            ContentBlock::Text(s) => {
                assert!(s.contains("audio/wav"), "missing audio mime_type in {s}");
            }
            other => panic!("expected Text block for Audio, got {other:?}"),
        }

        match &result.content[5] {
            ContentBlock::Text(s) => {
                assert!(s.contains("custom-content"), "missing Other payload in {s}");
            }
            other => panic!("expected Text block for Other, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn execute_preserves_mcp_is_error_flag_as_ok_tool_result() {
        let conn = FakeMcpConnection::returning_ok(
            "github",
            McpCallResult {
                content: vec![McpContent::Text("issue not found".to_string())],
                is_error: true,
            },
        );
        let tool = McpTool::new(conn, make_spec("get_issue", None, json!({})));

        let result = tool
            .execute(json!({"number": 999}))
            .await
            .expect("MCP isError=true must return Ok(ToolResult), not Err(ToolError)");

        assert!(result.is_error);
        assert_eq!(
            result.content,
            vec![ContentBlock::Text("issue not found".to_string())]
        );
    }

    #[tokio::test]
    async fn execute_maps_connection_error_to_tool_error_execution() {
        let conn = FakeMcpConnection::returning_err("github", anyhow::anyhow!("connection reset"));
        let tool = McpTool::new(conn, make_spec("create_issue", None, json!({})));

        let err = tool
            .execute(json!({"title": "bug"}))
            .await
            .expect_err("connection error must return Err(ToolError::Execution)");

        match err {
            ToolError::Execution { tool_name, message } => {
                assert_eq!(tool_name, "mcp__github__create_issue");
                assert!(
                    message.contains("connection reset"),
                    "expected underlying error in message, got: {message}"
                );
            }
            other => panic!("expected ToolError::Execution, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn execute_preserves_underlying_error_cause_chain() {
        let wrapped = anyhow::anyhow!("invalid params: missing required field 'title'")
            .context("MCP tool 'create_issue' call failed on server 'github'");
        let conn = FakeMcpConnection::returning_err("github", wrapped);
        let tool = McpTool::new(conn, make_spec("create_issue", None, json!({})));

        let err = tool
            .execute(json!({}))
            .await
            .expect_err("connection error must return Err(ToolError::Execution)");

        match err {
            ToolError::Execution { tool_name, message } => {
                assert_eq!(tool_name, "mcp__github__create_issue");
                assert!(
                    message.contains("invalid params: missing required field 'title'"),
                    "expected underlying cause chain to be preserved in message, got: {message}"
                );
            }
            other => panic!("expected ToolError::Execution, got {other:?}"),
        }
    }
}
