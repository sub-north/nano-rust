//! Native MCP stdio server core: newline-delimited JSON-RPC 2.0 over generic Read/Write.
//!
//! Implemented here:
//! - `initialize` (protocol version negotiation over MCP `2024-11-05`, `2025-03-26`, and
//!   `2025-06-18`, with `capabilities: {"tools": {}}` and `serverInfo.version: "1.0"`),
//!   `notifications/initialized` (no response), `ping` (`{}`), `tools/list`, and `tools/call`.
//! - The native 51-operation catalog (`operations` module), re-exported here as
//!   `operation_catalog()` and `operation_catalog_digest()`, and the production registry
//!   `operation_registry()`. `tools/list` advertises all 51 tools with MCP camelCase fields
//!   (`name`, `description`, `inputSchema`, `outputSchema`, `annotations`) in the original
//!   Python MCP server's registration order (`MCP_TOOL_ORDER`).
//! - `serve_stdio()`: serves the production registry over the process's real stdin/stdout
//!   until EOF, reserving stdout for newline-delimited JSON-RPC responses.
//! - Production `tools/call` dispatch: native read-only/static handlers are wired for
//!   `operation_identity`, `propose_test_environment`, `query_agent_knowledge`,
//!   `capability_preview_status`, and `execution_review_status`. Arguments are checked against
//!   the catalog schema first; an unknown parameter is refused with the original
//!   `name: unknown parameter ... (parameters: ...)` tool error. Every other known catalog
//!   tool returns a normal MCP tool-error result (`isError: true`, no JSON-RPC error) with text
//!   saying the tool is not yet wired in this native Rust MCP server, so calls fail fast
//!   instead of hanging. Unknown tool names are rejected with JSON-RPC `-32602` before dispatch.
//! - A registry-driven `ToolRegistry` trait with an in-memory `InMemoryRegistry` and two small
//!   placeholder example tools (`echo`, `identity`) used by the protocol tests (`example_registry`).
//!   Those placeholders are not part of the Nanolize operation catalog.
//! - JSON-RPC errors for malformed JSON (-32700), invalid requests (-32600), unknown methods
//!   (-32601), and invalid params/unknown tools (-32602). Expected tool-execution failures
//!   are returned as a `CallToolResult` with `isError: true`, as MCP hosts expect.
//! - One compact JSON response per line, flushed as it is written; notifications and blank
//!   lines produce no response.
//!
//! Remaining wiring for the shipping binary:
//! - Route the other 50 catalog tools' `tools/call` handlers to the native analysis,
//!   verification and job implementations, mapping expected `ValueError`/`OSError`/
//!   `RuntimeError`-style failures to `ToolError` text and emitting the same
//!   `content`/`structuredContent` shapes as the Python tools. Until then those calls return
//!   the explicit `isError: true` "not yet wired" result described above.
//! - Optional protocol surface not advertised today: pagination cursors on `tools/list`,
//!   initialization-state gating, and prompts/resources capabilities. The reference server
//!   advertises tools only.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};

pub use crate::operations::{ToolAnnotations, operation_catalog, operation_catalog_digest};

pub const LATEST_PROTOCOL_VERSION: &str = "2025-06-18";
pub const SUPPORTED_PROTOCOL_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
pub const SERVER_NAME: &str = "nanolize";
pub const SERVER_VERSION: &str = "1.0";

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;

/// Identity and optional presentation fields reported by `initialize`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerInfo {
    pub name: String,
    pub title: Option<String>,
    pub version: String,
    pub instructions: Option<String>,
}

impl Default for ServerInfo {
    fn default() -> Self {
        Self {
            name: SERVER_NAME.to_string(),
            title: Some("nanolize — simplify code with evidence".to_string()),
            version: SERVER_VERSION.to_string(),
            instructions: None,
        }
    }
}

/// One tool advertised by `tools/list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub input_schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<ToolAnnotations>,
}

impl ToolSpec {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Self {
        Self {
            name: name.into(),
            title: None,
            description: Some(description.into()),
            input_schema,
            output_schema: None,
            annotations: None,
        }
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    pub fn with_output_schema(mut self, schema: Value) -> Self {
        self.output_schema = Some(schema);
        self
    }

    pub fn with_annotations(mut self, annotations: ToolAnnotations) -> Self {
        self.annotations = Some(annotations);
        self
    }
}

/// An expected tool failure, reported to the host as a result with `isError: true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolError {
    message: String,
}

impl ToolError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ToolError {}

/// The `tools/call` result payload: content blocks, optional structured content, and error flag.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallResult {
    pub content: Vec<Value>,
    pub structured_content: Option<Value>,
    pub is_error: bool,
}

impl ToolCallResult {
    /// A plain text content block.
    pub fn text(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            content: vec![json!({"type": "text", "text": text})],
            structured_content: None,
            is_error: false,
        }
    }

    /// Structured JSON result: `structuredContent` plus a JSON text block in `content`.
    pub fn structured(value: Value) -> Self {
        let text = serde_json::to_string_pretty(&value).unwrap_or_else(|_| "null".to_string());
        Self {
            content: vec![json!({"type": "text", "text": text})],
            structured_content: Some(value),
            is_error: false,
        }
    }

    /// A tool execution error result (`isError: true`) with a text content block.
    pub fn error(message: impl Into<String>) -> Self {
        let mut result = Self::text(message);
        result.is_error = true;
        result
    }

    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("content".to_string(), Value::Array(self.content.clone()));
        if let Some(structured) = &self.structured_content {
            map.insert("structuredContent".to_string(), structured.clone());
        }
        map.insert("isError".to_string(), Value::Bool(self.is_error));
        Value::Object(map)
    }
}

/// The tool registry behind `tools/list` and `tools/call`.
pub trait ToolRegistry {
    /// The tools advertised by `tools/list`, in the order they should be listed.
    fn list_tools(&self) -> Vec<ToolSpec>;

    /// Run a registered tool with a JSON object of arguments.
    ///
    /// `Ok` is returned as the `tools/call` result (and may itself set `is_error`). `Err` for
    /// a known tool is reported as a tool execution error (`isError: true`). The server
    /// rejects unknown tool names with JSON-RPC `-32602` before calling this method.
    fn call_tool(
        &mut self,
        name: &str,
        arguments: &Map<String, Value>,
    ) -> Result<ToolCallResult, ToolError>;
}

type ToolHandler = Box<dyn FnMut(&Map<String, Value>) -> Result<ToolCallResult, ToolError>>;

struct RegisteredTool {
    spec: ToolSpec,
    handler: ToolHandler,
}

/// A small in-memory `ToolRegistry` for tests and for wiring individual tools incrementally.
#[derive(Default)]
pub struct InMemoryRegistry {
    tools: Vec<RegisteredTool>,
}

impl InMemoryRegistry {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    /// Register a tool, replacing an existing registration with the same name in place.
    pub fn register<F>(&mut self, spec: ToolSpec, handler: F) -> &mut Self
    where
        F: FnMut(&Map<String, Value>) -> Result<ToolCallResult, ToolError> + 'static,
    {
        let entry = RegisteredTool {
            spec,
            handler: Box::new(handler),
        };
        if let Some(existing) = self
            .tools
            .iter_mut()
            .find(|tool| tool.spec.name == entry.spec.name)
        {
            *existing = entry;
        } else {
            self.tools.push(entry);
        }
        self
    }

    /// Builder-style registration.
    pub fn with_tool<F>(mut self, spec: ToolSpec, handler: F) -> Self
    where
        F: FnMut(&Map<String, Value>) -> Result<ToolCallResult, ToolError> + 'static,
    {
        self.register(spec, handler);
        self
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

impl ToolRegistry for InMemoryRegistry {
    fn list_tools(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|tool| tool.spec.clone()).collect()
    }

    fn call_tool(
        &mut self,
        name: &str,
        arguments: &Map<String, Value>,
    ) -> Result<ToolCallResult, ToolError> {
        match self
            .tools
            .iter_mut()
            .find(|tool| tool.spec.name == name)
        {
            Some(tool) => (tool.handler)(arguments),
            None => Err(ToolError::new(format!("unknown tool: {name}"))),
        }
    }
}

fn read_only_annotations() -> ToolAnnotations {
    ToolAnnotations {
        read_only_hint: true,
        destructive_hint: false,
        idempotent_hint: true,
        open_world_hint: false,
    }
}

/// Placeholder example registry with an `echo` text tool and an `identity` structured tool.
///
/// These exist to exercise the protocol core and are not part of the Nanolize operation
/// catalog; production wiring replaces this registry with the real native tools.
pub fn example_registry() -> InMemoryRegistry {
    let mut registry = InMemoryRegistry::new();
    registry.register(
        ToolSpec::new(
            "echo",
            "Return the given text unchanged. Placeholder example tool for the MCP core.",
            json!({
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to return."}
                },
                "required": ["text"],
                "additionalProperties": false
            }),
        )
        .with_output_schema(json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"]
        }))
        .with_annotations(read_only_annotations()),
        |arguments| {
            let text = arguments
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| ToolError::new("echo: text must be a string"))?;
            Ok(ToolCallResult {
                content: vec![json!({"type": "text", "text": text})],
                structured_content: Some(json!({"text": text})),
                is_error: false,
            })
        },
    );
    registry.register(
        ToolSpec::new(
            "identity",
            "Return the arguments object unchanged as structured content. Placeholder example tool for the MCP core.",
            json!({
                "type": "object",
                "properties": {},
                "additionalProperties": true
            }),
        )
        .with_annotations(read_only_annotations()),
        |arguments| Ok(ToolCallResult::structured(Value::Object(arguments.clone()))),
    );
    registry
}

/// The original Python MCP server's tool registration order for `tools/list`.
///
/// This differs from `operation_catalog()`'s name-sorted order and preserves the order in which
/// `@server.tool(...)` decorated the 51 operations in `nanolize.mcp_server`.
pub const MCP_TOOL_ORDER: [&str; 51] = [
    "inspect_repository",
    "capture_baseline",
    "verify_repository",
    "discover_capabilities",
    "plan_capabilities",
    "propose_contract",
    "open_input_branch",
    "close_input_branch",
    "build_agent_knowledge",
    "export_agent_knowledge",
    "query_agent_knowledge",
    "bind_understanding",
    "capture_capability_baseline",
    "design_leaf_tests",
    "verify_capability_scope",
    "audit_check_scope",
    "check_installation",
    "create_run_report",
    "publish_report_site",
    "report_publication_status",
    "share_capability_preview",
    "capability_preview_status",
    "stop_capability_preview",
    "start_execution_review",
    "execution_review_status",
    "stop_execution_review",
    "submit_execution_review",
    "propose_test_environment",
    "prepare_test_environment",
    "prepare_codegraph",
    "build_code_index",
    "start_run_dashboard",
    "record_run_progress",
    "run_dashboard_status",
    "stop_run_dashboard",
    "stop_nanolize_processes",
    "operation_identity",
    "discover_evidence",
    "discover_performance_claims",
    "inspect_evidence",
    "export_verification_bundle",
    "verify_verification_bundle",
    "task_doctor",
    "try_runners",
    "execution_job_status",
    "cancel_execution_job",
    "resume_execution_job",
    "cleanup_execution_job",
    "hold_execution_job",
    "job_state",
    "job_operation",
];

/// Build the production registry with all 51 catalog operations.
///
/// Each `ToolSpec` carries the catalog's description, `inputSchema`, `outputSchema`, and
/// annotations. Handlers implement the native read-only/static operations
/// `operation_identity`, `propose_test_environment`, `query_agent_knowledge`,
/// `capability_preview_status`, and `execution_review_status`; every other known tool returns
/// a structured MCP tool-error result (`isError: true`) saying it is not yet wired.
pub fn operation_registry() -> InMemoryRegistry {
    let catalog = operation_catalog();
    let mut registry = InMemoryRegistry::new();
    for name in MCP_TOOL_ORDER {
        let entry = catalog
            .iter()
            .find(|entry| entry.get("name").and_then(Value::as_str) == Some(name))
            .unwrap_or_else(|| panic!("operation catalog is missing {name}"));
        let description = entry
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string);
        let input_schema = entry
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object"}));
        let output_schema = entry.get("output_schema").cloned();
        let annotations = entry
            .get("annotations")
            .and_then(Value::as_object)
            .map(|values| ToolAnnotations {
                read_only_hint: values
                    .get("readOnlyHint")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                destructive_hint: values
                    .get("destructiveHint")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                idempotent_hint: values
                    .get("idempotentHint")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                open_world_hint: values
                    .get("openWorldHint")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            });
        let spec = ToolSpec {
            name: name.to_string(),
            title: None,
            description,
            input_schema,
            output_schema,
            annotations,
        };
        let tool_name = name.to_string();
        registry.register(spec, move |arguments| call_operation(&tool_name, arguments));
    }
    registry
}

const STALE_SKILL: &str = "If a skill of the nanolize plugin told you to pass it, the plugin's skills are older than this runtime: install the plugin again.";
const UNKNOWN_PARAM_LIMIT: usize = 20;
const UNKNOWN_PARAM_NAMED: usize = 80;

fn argument_required_string<'a>(
    arguments: &'a Map<String, Value>,
    name: &str,
) -> Result<&'a str, ToolError> {
    match arguments.get(name) {
        Some(Value::String(value)) => Ok(value),
        Some(Value::Null) | None => Err(ToolError::new(format!(
            "ValueError: {name} is required"
        ))),
        Some(_) => Err(ToolError::new(format!(
            "ValueError: {name} must be a string"
        ))),
    }
}

fn call_operation(
    name: &str,
    arguments: &Map<String, Value>,
) -> Result<ToolCallResult, ToolError> {
    if let Some(definition) = crate::operations::find_operation(name) {
        let mut known: Vec<&str> = definition
            .properties
            .iter()
            .map(|property| property.name)
            .collect();
        known.sort_unstable();
        let mut unknown: Vec<&str> = arguments
            .keys()
            .map(String::as_str)
            .filter(|key| !known.contains(key))
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            let listed = unknown
                .iter()
                .take(UNKNOWN_PARAM_LIMIT)
                .map(|key| key.chars().take(UNKNOWN_PARAM_NAMED).collect::<String>())
                .collect::<Vec<_>>()
                .join(", ");
            let parameters = if known.is_empty() {
                "none".to_string()
            } else {
                known.join(", ")
            };
            return Ok(ToolCallResult::error(format!(
                "{name}: unknown parameter {listed} (parameters: {parameters}). {STALE_SKILL}"
            )));
        }
    }
    match name {
        "operation_identity" => call_operation_identity(arguments),
        "propose_test_environment" => {
            let path = argument_required_string(arguments, "path")?;
            match crate::operations::propose_test_environment(path) {
                Ok(value) => Ok(ToolCallResult::structured(value)),
                Err(message) => Err(ToolError::new(message)),
            }
        }
        "query_agent_knowledge" => call_query_agent_knowledge(arguments),
        "capability_preview_status" => {
            let preview_id = argument_required_string(arguments, "preview_id")?;
            match crate::operations::capability_preview_status(preview_id) {
                Ok(value) => Ok(ToolCallResult::structured(value)),
                Err(message) => Err(ToolError::new(message)),
            }
        }
        "execution_review_status" => {
            let state_root = argument_required_string(arguments, "state_root")?;
            let review_id = argument_required_string(arguments, "review_id")?;
            match crate::operations::execution_review_status(state_root, review_id) {
                Ok(value) => Ok(ToolCallResult::structured(value)),
                Err(message) => Err(ToolError::new(message)),
            }
        }
        _ => Ok(ToolCallResult::error(format!(
            "tool `{name}` is listed in the native operation catalog but is not yet wired in this native Rust MCP server; no action was performed"
        ))),
    }
}

fn call_query_agent_knowledge(
    arguments: &Map<String, Value>,
) -> Result<ToolCallResult, ToolError> {
    let package = match arguments.get("package") {
        Some(Value::String(_)) | Some(Value::Object(_)) => &arguments["package"],
        _ => {
            return Err(ToolError::new(
                "ValueError: Knowledge query requires a package object or package directory",
            ));
        }
    };
    let capability_id = match arguments.get("capability_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.as_str()),
        Some(_) => {
            return Err(ToolError::new("ValueError: Unknown selected capability"));
        }
    };
    let query = match arguments.get("query") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.as_str()),
        Some(_) => {
            return Err(ToolError::new(
                "ValueError: Knowledge query must be bounded text",
            ));
        }
    };
    let limit = match arguments.get("limit") {
        None | Some(Value::Null) => 20,
        Some(Value::Number(number)) => match number.as_i64() {
            Some(value) => value,
            None => {
                return Err(ToolError::new(
                    "ValueError: Knowledge query limit must be between 1 and 100",
                ));
            }
        },
        Some(_) => {
            return Err(ToolError::new(
                "ValueError: Knowledge query limit must be between 1 and 100",
            ));
        }
    };
    match crate::operations::query_agent_knowledge(package, capability_id, query, limit) {
        Ok(value) => Ok(ToolCallResult::structured(value)),
        Err(message) => Err(ToolError::new(message)),
    }
}

fn call_operation_identity(
    arguments: &Map<String, Value>,
) -> Result<ToolCallResult, ToolError> {
    let expected_digest = match arguments.get("expected_digest") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.as_str()),
        Some(_) => {
            return Err(ToolError::new(
                "ValueError: Expected operation digest must be a lowercase SHA-256",
            ));
        }
    };
    let include_catalog = match arguments.get("include_catalog") {
        None => false,
        Some(Value::Bool(value)) => *value,
        Some(_) => {
            return Err(ToolError::new(
                "ValueError: include_catalog must be a boolean",
            ));
        }
    };
    match crate::operations::operation_identity(expected_digest, include_catalog) {
        Ok(value) => Ok(ToolCallResult::structured(value)),
        Err(message) => Err(ToolError::new(format!("ValueError: {message}"))),
    }
}

fn success_response(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error_response(id: Value, code: i64, message: impl Into<String>) -> Value {
    let message = message.into();
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": code, "message": message}
    })
}

/// Newline-delimited JSON-RPC 2.0 MCP server over any `Read`/`Write` pair.
pub struct Server<R, W, T> {
    reader: BufReader<R>,
    writer: W,
    registry: T,
    info: ServerInfo,
}

impl<R: Read, W, T> Server<R, W, T> {
    pub fn new(reader: R, writer: W, registry: T) -> Self {
        Self::with_info(reader, writer, registry, ServerInfo::default())
    }

    pub fn with_info(reader: R, writer: W, registry: T, info: ServerInfo) -> Self {
        Self {
            reader: BufReader::new(reader),
            writer,
            registry,
            info,
        }
    }

    pub fn registry(&self) -> &T {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut T {
        &mut self.registry
    }

    pub fn info(&self) -> &ServerInfo {
        &self.info
    }

    pub fn info_mut(&mut self) -> &mut ServerInfo {
        &mut self.info
    }

    pub fn writer(&self) -> &W {
        &self.writer
    }

    pub fn writer_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    pub fn into_writer(self) -> W {
        self.writer
    }
}

impl<R, W, T: ToolRegistry> Server<R, W, T> {
    /// Handle one newline-delimited message. Returns the response to write, or `None` for
    /// notifications, blank lines, and client responses.
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(message) => self.handle_message(message),
            Err(_) => Some(error_response(Value::Null, PARSE_ERROR, "Parse error")),
        }
    }

    /// Dispatch one parsed JSON-RPC message. Returns the response value, or `None` when no
    /// response is sent.
    pub fn handle_message(&mut self, message: Value) -> Option<Value> {
        let Some(object) = message.as_object() else {
            return Some(error_response(
                Value::Null,
                INVALID_REQUEST,
                "Invalid Request: expected a JSON-RPC object",
            ));
        };
        let has_id = object.contains_key("id");
        if let Some(id_value) = object.get("id") {
            if !(id_value.is_string() || id_value.is_number() || id_value.is_null()) {
                return Some(error_response(
                    Value::Null,
                    INVALID_REQUEST,
                    "Invalid Request: id must be a string, number or null",
                ));
            }
        }
        let id = || object.get("id").cloned().unwrap_or(Value::Null);
        if object.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return if has_id {
                Some(error_response(
                    id(),
                    INVALID_REQUEST,
                    "Invalid Request: jsonrpc must be \"2.0\"",
                ))
            } else {
                None
            };
        }
        let method = match object.get("method") {
            Some(Value::String(method)) => method.clone(),
            Some(_) => {
                return if has_id {
                    Some(error_response(
                        id(),
                        INVALID_REQUEST,
                        "Invalid Request: method must be a string",
                    ))
                } else {
                    None
                };
            }
            None => {
                if object.contains_key("result") || object.contains_key("error") {
                    return None; // a response from the client; this server sends no requests
                }
                return if has_id {
                    Some(error_response(
                        id(),
                        INVALID_REQUEST,
                        "Invalid Request: method must be a string",
                    ))
                } else {
                    None
                };
            }
        };
        if !has_id || method.starts_with("notifications/") {
            // Notifications never receive a response. `notifications/initialized` and
            // `notifications/cancelled` need no server-side state in this core.
            return None;
        }
        let response_id = id();
        let params = match object.get("params") {
            None | Some(Value::Null) => None,
            Some(Value::Object(map)) => Some(map),
            Some(_) => {
                return Some(error_response(
                    response_id,
                    INVALID_PARAMS,
                    "Invalid params: params must be an object",
                ));
            }
        };
        match method.as_str() {
            "initialize" => Some(success_response(
                response_id,
                self.initialize_result(params),
            )),
            "ping" => Some(success_response(response_id, json!({}))),
            "tools/list" => {
                let tools = self.registry.list_tools();
                let tools = serde_json::to_value(tools).unwrap_or_else(|_| Value::Array(Vec::new()));
                Some(success_response(response_id, json!({"tools": tools})))
            }
            "tools/call" => self.call_tool_response(response_id, params),
            _ => Some(error_response(
                response_id,
                METHOD_NOT_FOUND,
                format!("Method not found: {method}"),
            )),
        }
    }

    fn initialize_result(&self, params: Option<&Map<String, Value>>) -> Value {
        let requested = params
            .and_then(|map| map.get("protocolVersion"))
            .and_then(Value::as_str);
        let version = match requested {
            Some(version) if SUPPORTED_PROTOCOL_VERSIONS.contains(&version) => version,
            _ => LATEST_PROTOCOL_VERSION,
        };
        let mut server_info = Map::new();
        server_info.insert("name".to_string(), json!(self.info.name));
        if let Some(title) = &self.info.title {
            server_info.insert("title".to_string(), json!(title));
        }
        server_info.insert("version".to_string(), json!(self.info.version));
        let mut result = Map::new();
        result.insert("protocolVersion".to_string(), json!(version));
        result.insert("capabilities".to_string(), json!({"tools": {}}));
        result.insert("serverInfo".to_string(), Value::Object(server_info));
        if let Some(instructions) = &self.info.instructions {
            result.insert("instructions".to_string(), json!(instructions));
        }
        Value::Object(result)
    }

    fn call_tool_response(
        &mut self,
        id: Value,
        params: Option<&Map<String, Value>>,
    ) -> Option<Value> {
        let Some(params) = params else {
            return Some(error_response(
                id,
                INVALID_PARAMS,
                "Invalid params: tools/call requires a params object",
            ));
        };
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return Some(error_response(
                id,
                INVALID_PARAMS,
                "Invalid params: tools/call requires a string tool name",
            ));
        };
        let empty = Map::new();
        let arguments = match params.get("arguments") {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(map)) => map,
            Some(_) => {
                return Some(error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: arguments must be an object",
                ));
            }
        };
        let known = self
            .registry
            .list_tools()
            .iter()
            .any(|tool| tool.name == name);
        if !known {
            return Some(error_response(
                id,
                INVALID_PARAMS,
                format!("Unknown tool: {name}"),
            ));
        }
        let result = match self.registry.call_tool(name, arguments) {
            Ok(result) => result,
            Err(error) => ToolCallResult::error(error.to_string()),
        };
        Some(success_response(id, result.to_json()))
    }
}

impl<R: Read, W: Write, T: ToolRegistry> Server<R, W, T> {
    /// Serve newline-delimited JSON-RPC messages until EOF, writing one compact JSON
    /// response per line and flushing after each response.
    pub fn serve(&mut self) -> io::Result<()> {
        let mut line = Vec::new();
        loop {
            line.clear();
            let read = self.reader.read_until(b'\n', &mut line)?;
            if read == 0 {
                break;
            }
            let response = match std::str::from_utf8(&line) {
                Ok(text) => self.handle_line(text),
                Err(_) => Some(error_response(Value::Null, PARSE_ERROR, "Parse error")),
            };
            if let Some(response) = response {
                self.write_response(&response)?;
            }
        }
        Ok(())
    }

    fn write_response(&mut self, response: &Value) -> io::Result<()> {
        let text = serde_json::to_string(response).map_err(io::Error::other)?;
        self.writer.write_all(text.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()
    }
}

/// Serve the production 51-operation MCP registry over stdin/stdout until EOF.
///
/// Stdout is reserved for newline-delimited JSON-RPC responses; diagnostics must go to stderr.
/// `main` should lock nothing ahead of this call; it can invoke this directly for `serve-mcp`.
pub fn serve_stdio() -> anyhow::Result<()> {
    let mut server = Server::new(
        io::stdin().lock(),
        io::stdout().lock(),
        operation_registry(),
    );
    server.serve()?;
    Ok(())
}

/// Convenience alias for a stdio server over the example registry: kept for the protocol core
/// tests and incremental example use. Production callers use [`serve_stdio`] instead.
pub fn stdio_server() -> Server<io::StdinLock<'static>, io::StdoutLock<'static>, InMemoryRegistry> {
    Server::new(io::stdin().lock(), io::stdout().lock(), example_registry())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Cursor;

    fn run_session(input: &str) -> Vec<Value> {
        run_session_with(input, example_registry(), ServerInfo::default())
    }

    fn run_session_with(
        input: &str,
        registry: InMemoryRegistry,
        info: ServerInfo,
    ) -> Vec<Value> {
        let mut server = Server::with_info(
            Cursor::new(input.as_bytes().to_vec()),
            Vec::<u8>::new(),
            registry,
            info,
        );
        server.serve().expect("serve in-memory session");
        let output = server.into_writer();
        let text = String::from_utf8(output).expect("responses are UTF-8");
        if text.is_empty() {
            return Vec::new();
        }
        assert!(text.ends_with('\n'), "responses must be newline terminated");
        text.lines()
            .map(|line| {
                assert!(!line.is_empty(), "empty response line");
                serde_json::from_str::<Value>(line).unwrap_or_else(|error| {
                    panic!("response line must be one JSON value: {line:?}: {error}")
                })
            })
            .collect()
    }

    #[test]
    fn stdio_session_drives_initialize_list_call_and_unknown_method() {
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"text":"hello"}}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"identity","arguments":{"alpha":1,"nested":{"b":true}}}}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"does_not_exist","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":6,"method":"resources/list"}"#,
            r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#,
        ]
        .join("\n")
            + "\n";
        let responses = run_session(&input);
        // Eight lines sent: the initialized notification produces no response.
        assert_eq!(responses.len(), 7);
        for response in &responses {
            assert_eq!(response["jsonrpc"], "2.0");
        }

        let initialize = &responses[0];
        assert_eq!(initialize["id"], 1);
        let result = &initialize["result"];
        assert_eq!(result["protocolVersion"], "2025-06-18");
        assert_eq!(result["capabilities"], json!({"tools": {}}));
        assert_eq!(result["serverInfo"]["name"], "nanolize");
        assert_eq!(result["serverInfo"]["version"], "1.0");
        assert_eq!(
            result["serverInfo"]["title"],
            "nanolize — simplify code with evidence"
        );

        let listed = &responses[1];
        assert_eq!(listed["id"], 2);
        let tools = listed["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["name"], "echo");
        assert_eq!(tools[1]["name"], "identity");
        assert_eq!(tools[0]["inputSchema"]["type"], "object");
        assert_eq!(tools[0]["annotations"]["readOnlyHint"], true);
        assert_eq!(tools[0]["annotations"]["destructiveHint"], false);
        assert!(tools[0].get("outputSchema").is_some());

        let echoed = &responses[2];
        assert_eq!(echoed["id"], 3);
        assert!(echoed.get("error").is_none());
        assert_eq!(echoed["result"]["isError"], false);
        assert_eq!(echoed["result"]["content"][0]["type"], "text");
        assert_eq!(echoed["result"]["content"][0]["text"], "hello");
        assert_eq!(echoed["result"]["structuredContent"], json!({"text": "hello"}));

        let identity = &responses[3];
        assert_eq!(identity["id"], 4);
        assert_eq!(
            identity["result"]["structuredContent"],
            json!({"alpha": 1, "nested": {"b": true}})
        );
        let content_text = identity["result"]["content"][0]["text"]
            .as_str()
            .expect("text content");
        assert_eq!(
            serde_json::from_str::<Value>(content_text).expect("content text is JSON"),
            json!({"alpha": 1, "nested": {"b": true}})
        );

        let unknown_tool = &responses[4];
        assert_eq!(unknown_tool["id"], 5);
        assert!(unknown_tool.get("result").is_none());
        assert_eq!(unknown_tool["error"]["code"], INVALID_PARAMS);
        assert!(unknown_tool["error"]["message"]
            .as_str()
            .expect("message")
            .contains("Unknown tool"));

        let unknown_method = &responses[5];
        assert_eq!(unknown_method["id"], 6);
        assert!(unknown_method.get("result").is_none());
        assert_eq!(unknown_method["error"]["code"], METHOD_NOT_FOUND);

        let ping = &responses[6];
        assert_eq!(ping["id"], 7);
        assert_eq!(ping["result"], json!({}));
    }

    #[test]
    fn negotiates_protocol_versions_and_reports_server_info() {
        let input = [
            r#"{"jsonrpc":"2.0","id":"old","method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2099-01-01"}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"initialize"}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
        ]
        .join("\n")
            + "\n";
        let responses = run_session(&input);
        assert_eq!(responses.len(), 4);
        assert_eq!(responses[0]["id"], "old");
        assert_eq!(responses[0]["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(responses[1]["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION);
        assert_eq!(responses[2]["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(responses[3]["result"]["protocolVersion"], "2025-03-26");
        for response in &responses {
            assert_eq!(response["result"]["capabilities"], json!({"tools": {}}));
            assert_eq!(response["result"]["serverInfo"]["version"], "1.0");
        }

        let custom_input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        ]
        .join("\n")
            + "\n";
        let custom_info = ServerInfo {
            name: "custom-server".to_string(),
            title: None,
            version: "9.9".to_string(),
            instructions: Some("Read-only test server.".to_string()),
        };
        let responses = run_session_with(custom_input.as_str(), InMemoryRegistry::new(), custom_info);
        assert_eq!(responses.len(), 2);
        let result = &responses[0]["result"];
        assert_eq!(result["serverInfo"]["name"], "custom-server");
        assert_eq!(result["serverInfo"]["version"], "9.9");
        assert!(result["serverInfo"].get("title").is_none());
        assert_eq!(result["instructions"], "Read-only test server.");
        assert_eq!(responses[1]["result"], json!({"tools": []}));
    }

    #[test]
    fn notifications_and_blank_lines_are_silent_and_malformed_json_is_parse_error() {
        let input = concat!(
            "\n",
            "   \n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{not json\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":1}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}\n"
        );
        let responses = run_session(input);
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["jsonrpc"], "2.0");
        assert_eq!(responses[0]["id"], Value::Null);
        assert!(responses[0].get("result").is_none());
        assert_eq!(responses[0]["error"]["code"], PARSE_ERROR);
        assert_eq!(responses[1]["id"], 9);
        assert_eq!(responses[1]["result"], json!({}));

        // Invalid UTF-8 is a parse error too, and the loop keeps serving after it.
        let mut input = b"{bad utf8: \xff}\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n".to_vec();
        input.push(b'\n');
        let mut server = Server::new(
            Cursor::new(input),
            Vec::<u8>::new(),
            example_registry(),
        );
        server.serve().expect("serve invalid utf-8 line");
        let output = String::from_utf8(server.into_writer()).expect("utf8 responses");
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines.len(), 2);
        let first: Value = serde_json::from_str(lines[0]).expect("first response");
        assert_eq!(first["error"]["code"], PARSE_ERROR);
        let second: Value = serde_json::from_str(lines[1]).expect("second response");
        assert_eq!(second["id"], 2);
        assert_eq!(second["result"], json!({}));
    }

    #[test]
    fn reports_invalid_requests_params_and_tool_execution_errors() {
        let input = [
            r#"[]"#,
            r#"{"id":1,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":"nope"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":"nope"}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"echo","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":6,"method":"initialize","params":[]}"#,
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"echo","arguments":{"text":7}}}"#,
        ]
        .join("\n")
            + "\n";
        let responses = run_session(&input);
        assert_eq!(responses.len(), 8);

        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[0]["error"]["code"], INVALID_REQUEST);

        assert_eq!(responses[1]["id"], 1);
        assert_eq!(responses[1]["error"]["code"], INVALID_REQUEST);

        assert_eq!(responses[2]["id"], 2);
        assert_eq!(responses[2]["error"]["code"], INVALID_PARAMS);

        assert_eq!(responses[3]["id"], 3);
        assert_eq!(responses[3]["error"]["code"], INVALID_PARAMS);

        assert_eq!(responses[4]["id"], 4);
        assert!(responses[4].get("error").is_none());
        assert_eq!(responses[4]["result"]["isError"], true);
        assert!(responses[4]["result"]["content"][0]["text"]
            .as_str()
            .expect("text")
            .contains("text must be a string"));

        assert_eq!(responses[5]["id"], 5);
        assert_eq!(responses[5]["error"]["code"], INVALID_PARAMS);

        assert_eq!(responses[6]["id"], 6);
        assert_eq!(responses[6]["error"]["code"], INVALID_PARAMS);

        assert_eq!(responses[7]["id"], 7);
        assert_eq!(responses[7]["result"]["isError"], true);
    }

    #[test]
    fn custom_registry_registration_and_replacement_work() {
        let mut registry = InMemoryRegistry::new();
        assert!(registry.is_empty());
        registry.register(
            ToolSpec::new(
                "add",
                "Add two integers.",
                json!({
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"]
                }),
            ),
            |arguments| {
                let a = arguments
                    .get("a")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| ToolError::new("add: a must be an integer"))?;
                let b = arguments
                    .get("b")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| ToolError::new("add: b must be an integer"))?;
                Ok(ToolCallResult::structured(json!({"sum": a + b})))
            },
        );
        assert_eq!(registry.len(), 1);

        let mut server = Server::new(
            Cursor::new(Vec::<u8>::new()),
            Vec::<u8>::new(),
            registry,
        );
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": "c1",
                "method": "tools/call",
                "params": {"name": "add", "arguments": {"a": 2, "b": 3}}
            }))
            .expect("tool call response");
        assert_eq!(response["id"], "c1");
        assert_eq!(response["result"]["isError"], false);
        assert_eq!(response["result"]["structuredContent"], json!({"sum": 5}));
        let content_text = response["result"]["content"][0]["text"]
            .as_str()
            .expect("text content");
        assert_eq!(
            serde_json::from_str::<Value>(content_text).expect("content text is JSON"),
            json!({"sum": 5})
        );

        // Replace the registration in place: one tool stays, new handler and description win.
        server.registry_mut().register(
            ToolSpec::new(
                "add",
                "Add two integers (v2).",
                json!({"type": "object"}),
            ),
            |arguments| {
                let a = arguments.get("a").and_then(Value::as_i64).unwrap_or(0);
                let b = arguments.get("b").and_then(Value::as_i64).unwrap_or(0);
                Ok(ToolCallResult::structured(json!({"sum": a + b, "v": 2})))
            },
        );
        assert_eq!(server.registry().len(), 1);
        let listed = server
            .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
            .expect("list response");
        let tools = listed["result"]["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["description"], "Add two integers (v2).");
        let replaced = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "add", "arguments": {"a": 4, "b": 5}}
            }))
            .expect("replaced tool response");
        assert_eq!(
            replaced["result"]["structuredContent"],
            json!({"sum": 9, "v": 2})
        );

        // Notifications (known or unknown) never produce a response; unknown requests do.
        assert!(server
            .handle_message(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .is_none());
        assert!(server
            .handle_message(json!({"jsonrpc": "2.0", "method": "nope"}))
            .is_none());
        let unknown = server
            .handle_message(json!({"jsonrpc": "2.0", "id": 4, "method": "nope"}))
            .expect("unknown method response");
        assert_eq!(unknown["error"]["code"], METHOD_NOT_FOUND);
        assert!(server.writer().is_empty());
        assert_eq!(server.info().version, "1.0");
        let _writer = server.into_writer();
    }

    #[test]
    fn catalog_and_digest_reexports_match_reference_contract() {
        let catalog = operation_catalog();
        assert_eq!(catalog.len(), 51);
        let names: Vec<&str> = catalog
            .iter()
            .map(|entry| entry["name"].as_str().expect("catalog name"))
            .collect();
        assert_eq!(names.first().copied(), Some("audit_check_scope"));
        assert_eq!(names.last().copied(), Some("verify_verification_bundle"));
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(
            operation_catalog_digest(),
            "86d44433067e9d6d315844ef14e35788f0ea18c60383eb4071199ad978db88c4"
        );
        for name in MCP_TOOL_ORDER {
            assert!(names.contains(&name), "catalog missing {name}");
        }
        assert_eq!(operation_registry().len(), 51);
    }

    #[test]
    fn initialize_and_tools_list_expose_all_51_operations_in_registration_order() {
        use std::collections::HashMap;

        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        ]
        .join("\n")
            + "\n";
        let responses = run_session_with(&input, operation_registry(), ServerInfo::default());
        assert_eq!(responses.len(), 2);

        let initialize = &responses[0]["result"];
        assert_eq!(initialize["protocolVersion"], LATEST_PROTOCOL_VERSION);
        assert_eq!(initialize["capabilities"], json!({"tools": {}}));
        assert_eq!(initialize["serverInfo"]["name"], "nanolize");
        assert_eq!(initialize["serverInfo"]["version"], "1.0");

        let tools = responses[1]["result"]["tools"]
            .as_array()
            .expect("tools array");
        assert_eq!(tools.len(), 51);
        let listed_names: Vec<&str> = tools
            .iter()
            .map(|tool| tool["name"].as_str().expect("tool name"))
            .collect();
        assert_eq!(listed_names, MCP_TOOL_ORDER);
        assert_eq!(listed_names.first().copied(), Some("inspect_repository"));
        assert_eq!(listed_names.last().copied(), Some("job_operation"));

        let catalog: HashMap<String, Value> = operation_catalog()
            .into_iter()
            .map(|entry| {
                (
                    entry["name"].as_str().expect("catalog name").to_string(),
                    entry,
                )
            })
            .collect();
        assert_eq!(catalog.len(), 51);
        for tool in tools {
            let name = tool["name"].as_str().expect("tool name");
            let entry = catalog.get(name).unwrap_or_else(|| panic!("missing catalog {name}"));
            assert_eq!(tool["description"], entry["description"]);
            assert_eq!(tool["inputSchema"], entry["input_schema"]);
            assert_eq!(tool["outputSchema"], entry["output_schema"]);
            assert_eq!(tool["annotations"], entry["annotations"]);
            assert!(tool.get("title").is_none());
            assert_eq!(tool["inputSchema"]["type"], "object");
            assert_eq!(tool["inputSchema"]["title"], format!("{name}Arguments"));
            assert!(tool["inputSchema"]["properties"].is_object());
            assert_eq!(tool["outputSchema"]["type"], "object");
            assert_eq!(tool["outputSchema"]["title"], format!("{name}DictOutput"));
            for flag in [
                "readOnlyHint",
                "destructiveHint",
                "idempotentHint",
                "openWorldHint",
            ] {
                assert!(
                    tool["annotations"][flag].is_boolean(),
                    "{name} annotation {flag} must be boolean"
                );
            }
            // Original MCP listing uses camelCase with policy separate from the tool object.
            assert!(tool.get("input_schema").is_none());
            assert!(tool.get("policy").is_none());
        }
    }

    #[test]
    fn tools_call_dispatches_operation_identity_and_reports_unwired_known_tools() {
        let expected = operation_catalog_digest();
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"operation_identity","arguments":{}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"operation_identity","arguments":{"include_catalog":true}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"operation_identity","arguments":{"expected_digest":"not-a-digest"}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"capture_baseline","arguments":{}}}"#.to_string(),
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"does_not_exist","arguments":{}}}"#.to_string(),
            format!(
                r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"operation_identity","arguments":{{"expected_digest":"{expected}"}}}}}}"#
            ),
        ]
        .join("\n")
            + "\n";
        let responses = run_session_with(&input, operation_registry(), ServerInfo::default());
        assert_eq!(responses.len(), 6);

        let identity = &responses[0]["result"];
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(identity["isError"], false);
        assert_eq!(identity["structuredContent"]["operation"], "identity");
        assert_eq!(identity["structuredContent"]["schema_version"], 1);
        assert_eq!(identity["structuredContent"]["version"], "1.0");
        assert_eq!(identity["structuredContent"]["operation_count"], 51);
        assert_eq!(
            identity["structuredContent"]["operation_contract_digest"],
            "86d44433067e9d6d315844ef14e35788f0ea18c60383eb4071199ad978db88c4"
        );
        assert_eq!(identity["structuredContent"]["compatibility"], "unknown");
        assert!(identity["structuredContent"].get("catalog").is_none());
        let text = identity["content"][0]["text"].as_str().expect("text content");
        assert_eq!(
            serde_json::from_str::<Value>(text).expect("identity content text is JSON"),
            identity["structuredContent"]
        );

        let with_catalog = &responses[1]["result"];
        assert_eq!(responses[1]["id"], 2);
        assert_eq!(with_catalog["isError"], false);
        let catalog = with_catalog["structuredContent"]["catalog"]
            .as_array()
            .expect("embedded catalog");
        assert_eq!(catalog.len(), 51);
        assert_eq!(catalog[0]["name"], "audit_check_scope");
        assert_eq!(catalog[50]["name"], "verify_verification_bundle");

        let invalid_digest = &responses[2]["result"];
        assert_eq!(responses[2]["id"], 3);
        assert!(responses[2].get("error").is_none());
        assert_eq!(invalid_digest["isError"], true);
        assert!(invalid_digest["content"][0]["text"]
            .as_str()
            .expect("error text")
            .contains("Expected operation digest must be a lowercase SHA-256"));

        let unwired = &responses[3]["result"];
        assert_eq!(responses[3]["id"], 4);
        assert!(responses[3].get("error").is_none());
        assert_eq!(unwired["isError"], true);
        let unwired_text = unwired["content"][0]["text"].as_str().expect("text");
        assert!(unwired_text.contains("capture_baseline"), "{unwired_text}");
        assert!(unwired_text.contains("not yet wired"), "{unwired_text}");
        assert!(unwired.get("structuredContent").is_none());

        let unknown = &responses[4];
        assert_eq!(unknown["id"], 5);
        assert!(unknown.get("result").is_none());
        assert_eq!(unknown["error"]["code"], INVALID_PARAMS);
        assert!(unknown["error"]["message"]
            .as_str()
            .expect("message")
            .contains("Unknown tool: does_not_exist"));

        let aligned = &responses[5]["result"];
        assert_eq!(responses[5]["id"], 6);
        assert_eq!(aligned["isError"], false);
        assert_eq!(aligned["structuredContent"]["compatibility"], "aligned");
    }

    static MCP_TEMP_COUNTER: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
    static MCP_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn mcp_temp_dir(label: &str) -> std::path::PathBuf {
        let sequence = MCP_TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let directory = std::env::temp_dir().join(format!(
            "subnano-mcp-{label}-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).expect("create temp test directory");
        directory
    }

    fn call_catalog_tool(name: &str, arguments: Value) -> Value {
        let message = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        });
        let responses = run_session_with(
            &format!("{message}\n"),
            operation_registry(),
            ServerInfo::default(),
        );
        assert_eq!(responses.len(), 1);
        responses.into_iter().next().expect("tool response")
    }

    fn assert_structured_success(response: &Value) -> &Value {
        assert!(response.get("error").is_none(), "unexpected JSON-RPC error: {response}");
        let result = &response["result"];
        assert_eq!(result["isError"], false, "tool failed: {result}");
        assert_eq!(result["content"][0]["type"], "text");
        let text = result["content"][0]["text"].as_str().expect("text content");
        let parsed: Value = serde_json::from_str(text).expect("content text is JSON");
        assert_eq!(&parsed, &result["structuredContent"]);
        &result["structuredContent"]
    }

    fn valid_knowledge_package() -> Value {
        let limitations = json!([
            "This package contains selected semantic requirements, not original implementation, tests or history.",
            "Static relationships between capabilities cannot establish complete behavior or semantic equivalence.",
            "Unknown requirements remain explicit; a smaller source target never authorizes dropping selected behavior.",
            "Content filters reject obvious implementation text, but do not prove source isolation or prevent prose from reproducing an implementation.",
            "Use a fresh implementer context and a separately restricted workspace; the original's frozen tests belong to the verifier, and its source is read only from the files a job lends for a call.",
            "Package digests detect changes relative to a trusted receipt; they are not signatures or evidence of correctness."
        ]);
        let evidence_id = "e-0123456789abcdef01234567";
        let unknown_dimension = json!({
            "status": "unknown",
            "contract_ids": [],
            "evidence_ids": [],
            "verified": false,
            "complete_specification_established": false
        });
        let input_dimension = json!({
            "status": "evidence_available",
            "contract_ids": ["c1"],
            "evidence_ids": [evidence_id],
            "verified": false,
            "complete_specification_established": false
        });
        let requirement_evidence = json!({
            "core": {
                "typed_interfaces": unknown_dimension,
                "input_validation": input_dimension,
                "automatic_behavior": unknown_dimension,
                "diagnostics": unknown_dimension,
                "performance": unknown_dimension,
                "legacy_compatibility": unknown_dimension
            }
        });
        let mut unsigned = json!({
            "schema_version": 1,
            "operation": "agent_knowledge_package",
            "overview": "A concise overview.",
            "behavior_verified": false,
            "bindings": {
                "manifest_sha256": "a".repeat(64),
                "capabilities_sha256": "b".repeat(64),
                "source_binding": {}
            },
            "scope": {
                "kept": ["core"],
                "removed_count": 0,
                "mode": "rewrite",
                "scope_policy": "explicit"
            },
            "source_budget": {
                "metric": "tokens",
                "baseline_tokens": 1000,
                "target_tokens": 500,
                "target_percent": 50,
                "tokenizer": {"library": "tiktoken", "version": "0.12.0", "encoding": "cl100k_base"},
                "estimate_only": true,
                "policy": "advisory"
            },
            "capabilities": [{
                "id": "core",
                "label": "Core",
                "description": "Core behavior",
                "parent": null,
                "depends_on": []
            }],
            "contracts": [
                {
                    "id": "global",
                    "capabilities": [],
                    "kind": "behavior",
                    "statement": "Keep global behavior",
                    "status": "reviewed",
                    "evidence_ids": [evidence_id],
                    "details": {}
                },
                {
                    "id": "c1",
                    "capabilities": ["core"],
                    "kind": "behavior",
                    "statement": "Core returns sorted values",
                    "status": "reviewed",
                    "evidence_ids": [evidence_id],
                    "details": {"outputs": ["Sorted list"], "preconditions": ["Sorted input"]}
                },
                {
                    "id": "c2",
                    "capabilities": ["core"],
                    "kind": "unknown",
                    "statement": "Unknown edge behavior",
                    "status": "unknown",
                    "evidence_ids": [],
                    "details": {}
                }
            ],
            "relations": [],
            "evidence": [{
                "id": evidence_id,
                "kind": "review",
                "description": "Host-authored capability summary."
            }],
            "blocking_issues": [],
            "limitations": limitations,
            "rewrite_policy": {"objective": "Keep behavior", "requirements": []},
            "requirement_evidence": requirement_evidence
        });
        let digest = crate::operations::sha256_hex(
            crate::operations::canonical_json(&unsigned).as_bytes(),
        );
        unsigned["package_sha256"] = json!(digest);
        unsigned
    }

    #[test]
    fn tools_call_propose_test_environment_returns_static_proposal() {
        let directory = mcp_temp_dir("proposal");
        std::fs::write(
            directory.join("pyproject.toml"),
            r#"[project]
name = "demo"
requires-python = ">=3.10"
dependencies = ["requests>=2", "./local-path", "demo"]

[project.optional-dependencies]
test = ["pytest>=7", "pytest-xdist"]
docs = ["sphinx"]

[tool.poetry]
"#,
        )
        .expect("write pyproject");
        std::fs::write(
            directory.join("tox.ini"),
            "[testenv]\ndeps =\n    pytest-cov\n    py310: numpy\ncommands =\n    pytest -q\n",
        )
        .expect("write tox.ini");
        std::fs::write(directory.join("requirements-test.txt"), "coverage>=7\n")
            .expect("write requirements");
        std::fs::write(directory.join("setup.py"), "raise SystemExit('never run')\n")
            .expect("write setup.py");
        std::fs::create_dir_all(directory.join("demo")).expect("create package");
        std::fs::write(directory.join("demo/__init__.py"), "").expect("write package init");
        let path = directory.to_string_lossy().into_owned();
        let response = call_catalog_tool(
            "propose_test_environment",
            json!({"path": path}),
        );
        let structured = assert_structured_success(&response);
        assert_eq!(structured["schema_version"], 1);
        assert_eq!(structured["operation"], "test_environment_proposal");
        assert!(structured["created_at"]
            .as_str()
            .expect("created_at")
            .ends_with("+00:00"));
        assert_eq!(structured["project"]["name"], "demo");
        assert_eq!(structured["project"]["requires_python"], ">=3.10");
        assert_eq!(structured["project"]["import_names"], json!(["demo"]));
        assert_eq!(
            structured["runtime_dependencies"],
            json!(["requests>=2", "./local-path", "demo"])
        );
        let test_deps: Vec<&str> = structured["test_dependencies"]
            .as_array()
            .expect("test deps")
            .iter()
            .filter_map(|row| row["requirement"].as_str())
            .collect();
        assert_eq!(test_deps, vec!["pytest>=7", "pytest-xdist", "pytest-cov", "coverage>=7"]);
        assert_eq!(
            structured["conditional_dependencies"][0]["requirement"],
            "numpy"
        );
        assert_eq!(
            structured["conditional_dependencies"][0]["condition"],
            "py310"
        );
        assert_eq!(structured["other_groups"]["extra:docs"], json!(["sphinx"]));
        assert_eq!(
            structured["test_commands"][0]["command"],
            "pytest -q"
        );
        assert_eq!(
            structured["suggested_requirements"],
            json!(["requests>=2", "pytest>=7", "pytest-xdist", "pytest-cov", "coverage>=7"])
        );
        let excluded: Vec<(&str, &str)> = structured["excluded_requirements"]
            .as_array()
            .expect("excluded")
            .iter()
            .map(|row| {
                (
                    row["requirement"].as_str().expect("requirement"),
                    row["reason"].as_str().expect("reason"),
                )
            })
            .collect();
        assert_eq!(
            excluded,
            vec![("./local-path", "local_path"), ("demo", "target_project_itself")]
        );
        assert!(structured["notes"]
            .as_array()
            .expect("notes")
            .iter()
            .any(|note| note.as_str().is_some_and(|text| text.contains("Poetry"))));
        assert!(structured["notes"]
            .as_array()
            .expect("notes")
            .iter()
            .any(|note| note.as_str().is_some_and(|text| text.contains("setup.py was not executed"))));
        assert!(structured["next_step"]
            .as_str()
            .expect("next_step")
            .contains("Review suggested_requirements"));

        // Errors and unknown parameters are tool errors, never fake successes.
        let missing = call_catalog_tool("propose_test_environment", json!({}));
        assert_eq!(missing["result"]["isError"], true);
        assert!(missing["result"]["content"][0]["text"]
            .as_str()
            .expect("error text")
            .contains("path is required"));
        let unknown = call_catalog_tool(
            "propose_test_environment",
            json!({"path": path, "bogus": true}),
        );
        assert_eq!(unknown["result"]["isError"], true);
        let unknown_text = unknown["result"]["content"][0]["text"]
            .as_str()
            .expect("error text");
        assert!(unknown_text.contains("propose_test_environment: unknown parameter bogus"));
        assert!(unknown_text.contains("(parameters: path)"));
        assert!(unknown_text.contains(STALE_SKILL));

        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn tools_call_query_agent_knowledge_queries_object_and_directory() {
        let package = valid_knowledge_package();
        let response = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": package, "query": "sorted", "limit": 20}),
        );
        let structured = assert_structured_success(&response);
        assert_eq!(structured["schema_version"], 1);
        assert_eq!(structured["operation"], "knowledge_query");
        assert_eq!(structured["package_sha256"], package["package_sha256"]);
        assert_eq!(structured["global_contracts"].as_array().map(Vec::len), Some(1));
        assert_eq!(structured["global_contracts"][0]["id"], "global");
        assert_eq!(structured["matches"].as_array().map(Vec::len), Some(1));
        assert_eq!(structured["matches"][0]["id"], "c1");
        assert_eq!(structured["matched_contracts"], 1);
        assert_eq!(structured["returned_contracts"], 1);
        assert_eq!(structured["omitted_contracts"], 0);
        assert_eq!(structured["evidence"].as_array().map(Vec::len), Some(1));
        assert_eq!(
            structured["evidence"][0]["id"],
            "e-0123456789abcdef01234567"
        );
        assert_eq!(structured["scope_blocked"], false);
        assert_eq!(structured["truncated"], false);
        assert_eq!(
            structured["requirement_evidence"]["core"]["input_validation"]["contract_count"],
            1
        );
        assert_eq!(
            structured["requirement_evidence"]["core"]["input_validation"]["evidence_count"],
            1
        );
        assert_eq!(
            structured["full_package_files"],
            json!([
                "index.json",
                "overview.md",
                "capabilities.json",
                "contracts.jsonl",
                "relations.jsonl",
                "evidence.jsonl"
            ])
        );

        // Focused capability query keeps global contracts and the capability unknowns visible.
        let focused = call_catalog_tool(
            "query_agent_knowledge",
            json!({
                "package": package,
                "capability_id": "core",
                "query": "returns sorted",
                "limit": 1
            }),
        );
        let focused_value = assert_structured_success(&focused);
        assert_eq!(focused_value["matches"].as_array().map(Vec::len), Some(1));
        assert_eq!(focused_value["matches"][0]["id"], "c1");
        assert_eq!(focused_value["global_contracts"].as_array().map(Vec::len), Some(1));

        // Errors: unknown capability, invalid limit, tampered digest, unknown parameter.
        let unknown_capability = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": package, "capability_id": "missing"}),
        );
        assert_eq!(unknown_capability["result"]["isError"], true);
        assert!(unknown_capability["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("Unknown selected capability"));
        let bad_limit = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": package, "limit": 0}),
        );
        assert_eq!(bad_limit["result"]["isError"], true);
        assert!(bad_limit["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("Knowledge query limit must be between 1 and 100"));
        let bad_type = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": package, "capability_id": 7}),
        );
        assert_eq!(bad_type["result"]["isError"], true);
        assert!(bad_type["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("Unknown selected capability"));
        let mut tampered = package.clone();
        tampered["overview"] = json!("Changed overview.");
        let tampered_response = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": tampered}),
        );
        assert_eq!(tampered_response["result"]["isError"], true);
        assert!(tampered_response["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("Agent knowledge package digest mismatch"));
        let unknown_param = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": package, "extra": 1}),
        );
        assert_eq!(unknown_param["result"]["isError"], true);
        let unknown_text = unknown_param["result"]["content"][0]["text"]
            .as_str()
            .expect("error");
        assert!(unknown_text.contains("unknown parameter extra"));
        assert!(unknown_text.contains("(parameters: capability_id, limit, package, query)"));

        // Fixed-file package directory read with digest/count validation.
        let directory = mcp_temp_dir("knowledge-package");
        let overview = b"overview\n";
        let capabilities =
            serde_json::to_vec(&package["capabilities"]).expect("capabilities json");
        let jsonl = |field: &str| -> Vec<u8> {
            let mut text = String::new();
            for item in package[field].as_array().expect("rows") {
                text.push_str(&serde_json::to_string(item).expect("row json"));
                text.push('\n');
            }
            text.into_bytes()
        };
        let payloads: [(&str, Vec<u8>); 5] = [
            ("overview.md", overview.to_vec()),
            ("capabilities.json", capabilities),
            ("contracts.jsonl", jsonl("contracts")),
            ("relations.jsonl", jsonl("relations")),
            ("evidence.jsonl", jsonl("evidence")),
        ];
        let mut files_map = Map::new();
        for (name, body) in &payloads {
            std::fs::write(directory.join(name), body).expect("write package file");
            files_map.insert(
                name.to_string(),
                json!({
                    "sha256": crate::operations::sha256_hex(body),
                    "bytes": body.len()
                }),
            );
        }
        let mut metadata = package.as_object().cloned().expect("package object");
        for field in ["capabilities", "contracts", "relations", "evidence"] {
            metadata.remove(field);
        }
        let index = json!({
            "schema_version": 1,
            "operation": "agent_knowledge_index",
            "package": Value::Object(metadata),
            "files": Value::Object(files_map),
            "counts": {
                "capabilities": package["capabilities"].as_array().map(Vec::len).unwrap_or(0),
                "contracts": package["contracts"].as_array().map(Vec::len).unwrap_or(0),
                "relations": package["relations"].as_array().map(Vec::len).unwrap_or(0),
                "evidence": package["evidence"].as_array().map(Vec::len).unwrap_or(0)
            }
        });
        std::fs::write(
            directory.join("index.json"),
            serde_json::to_vec(&index).expect("index json"),
        )
        .expect("write index");
        let directory_path = directory.to_string_lossy().into_owned();
        let from_directory = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": directory_path, "query": "sorted"}),
        );
        let directory_value = assert_structured_success(&from_directory);
        assert_eq!(directory_value["matches"][0]["id"], "c1");
        assert_eq!(directory_value["global_contracts"][0]["id"], "global");

        // Tampered directory file is refused with a digest error.
        std::fs::write(directory.join("contracts.jsonl"), b"{}\n").expect("tamper contracts");
        let tampered_directory = call_catalog_tool(
            "query_agent_knowledge",
            json!({"package": directory_path}),
        );
        assert_eq!(tampered_directory["result"]["isError"], true);
        assert!(tampered_directory["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("Knowledge file digest mismatch"));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn tools_call_capability_preview_status_reads_receipt_without_token() {
        let _guard = MCP_ENV_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let base = mcp_temp_dir("preview-state");
        let old_xdg = std::env::var_os("XDG_STATE_HOME");
        unsafe {
            std::env::set_var("XDG_STATE_HOME", &base);
        }
        let previews = base.join("nanolize").join("previews");
        let expired_id = "0123456789abcdef0123456789abcdef";
        let expired_dir = previews.join(expired_id);
        std::fs::create_dir_all(&expired_dir).expect("create preview dir");
        std::fs::write(
            expired_dir.join("state.json"),
            serde_json::to_vec(&json!({
                "preview_id": expired_id,
                "status": "expired",
                "provider": "cloudflare_quick_tunnel",
                "public_url": "https://example.trycloudflare.com",
                "started_at": "2026-01-01T00:00:00+00:00",
                "expires_at": "2026-01-01T01:00:00+00:00",
                "ttl_seconds": 3600,
                "control_token": "must-not-leak-token"
            }))
            .expect("state json"),
        )
        .expect("write state");
        std::fs::write(
            expired_dir.join("config.json"),
            serde_json::to_vec(&json!({"control_token": "must-not-leak-token"}))
                .expect("config json"),
        )
        .expect("write config");

        let response = call_catalog_tool(
            "capability_preview_status",
            json!({"preview_id": expired_id}),
        );
        let structured = assert_structured_success(&response);
        assert_eq!(structured["preview_id"], expired_id);
        assert_eq!(structured["status"], "expired");
        assert_eq!(structured["provider"], "cloudflare_quick_tunnel");
        assert_eq!(
            structured["public_url"],
            "https://example.trycloudflare.com"
        );
        assert_eq!(structured["ttl_seconds"], 3600);
        assert!(structured.get("control_token").is_none());
        assert!(!response.to_string().contains("must-not-leak-token"));

        // A live-looking preview whose worker does not answer becomes unavailable, with no token.
        let unavailable_id = "fedcba9876543210fedcba9876543210";
        let unavailable_dir = previews.join(unavailable_id);
        std::fs::create_dir_all(&unavailable_dir).expect("create unavailable preview dir");
        std::fs::write(
            unavailable_dir.join("state.json"),
            serde_json::to_vec(&json!({
                "preview_id": unavailable_id,
                "status": "ready",
                "provider": "cloudflare_quick_tunnel",
                "control_port": 1
            }))
            .expect("state json"),
        )
        .expect("write state");
        std::fs::write(
            unavailable_dir.join("config.json"),
            serde_json::to_vec(&json!({"control_token": "second-secret-token"}))
                .expect("config json"),
        )
        .expect("write config");
        let unavailable = call_catalog_tool(
            "capability_preview_status",
            json!({"preview_id": unavailable_id}),
        );
        let unavailable_value = assert_structured_success(&unavailable);
        assert_eq!(unavailable_value["status"], "unavailable");
        assert!(!unavailable.to_string().contains("second-secret-token"));

        let invalid = call_catalog_tool(
            "capability_preview_status",
            json!({"preview_id": "not-an-id"}),
        );
        assert_eq!(invalid["result"]["isError"], true);
        assert!(invalid["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("preview_id must be a 32-character preview identifier"));
        let missing = call_catalog_tool(
            "capability_preview_status",
            json!({"preview_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}),
        );
        assert_eq!(missing["result"]["isError"], true);
        assert!(missing["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("state.json"));

        unsafe {
            match old_xdg {
                Some(value) => std::env::set_var("XDG_STATE_HOME", value),
                None => std::env::remove_var("XDG_STATE_HOME"),
            }
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn tools_call_execution_review_status_reads_control_and_filters_receipt() {
        let state_root = mcp_temp_dir("review-state");
        let review_id = "abcdefabcdefabcdefabcdefabcdefab";
        let directory = state_root.join("reviews").join(review_id);
        std::fs::create_dir_all(&directory).expect("create review dir");
        let write_receipt = |url: &str| {
            std::fs::write(
                directory.join("receipt.json"),
                serde_json::to_vec(&json!({
                    "review_id": review_id,
                    "status": "running",
                    "url": url,
                    "local_url": url,
                    "state_root": state_root.to_string_lossy(),
                    "public": false,
                    "api_only": false,
                    "control_token": "must-not-leak-review-token",
                    "secret_extra": "filtered-field"
                }))
                .expect("receipt json"),
            )
            .expect("write receipt");
        };
        write_receipt("http://127.0.0.1:1");
        std::fs::write(
            directory.join("control.json"),
            serde_json::to_vec(&json!({
                "token": "review-secret-token",
                "page_key": "page-key"
            }))
            .expect("control json"),
        )
        .expect("write control");
        let root_text = state_root.to_string_lossy().into_owned();
        let unavailable = call_catalog_tool(
            "execution_review_status",
            json!({"state_root": root_text, "review_id": review_id}),
        );
        let unavailable_value = assert_structured_success(&unavailable);
        assert_eq!(unavailable_value["review_id"], review_id);
        assert_eq!(unavailable_value["status"], "unavailable");
        assert_eq!(unavailable_value["url"], "http://127.0.0.1:1/?key=page-key");
        assert!(unavailable_value.get("secret_extra").is_none());
        assert!(unavailable_value.get("control_token").is_none());
        assert!(!unavailable.to_string().contains("review-secret-token"));
        assert!(!unavailable.to_string().contains("filtered-field"));

        // A live loopback control channel answers with the service status.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind fake review");
        let port = listener.local_addr().expect("listener addr").port();
        let handle = std::thread::spawn(move || {
            use std::io::{Read as _, Write as _};
            let (mut stream, _) = listener.accept().expect("accept control request");
            let mut buffer = [0u8; 4096];
            let count = stream.read(&mut buffer).expect("read request");
            let request = String::from_utf8_lossy(&buffer[..count]).into_owned();
            assert!(request.starts_with("GET /_control/status HTTP/1.0"), "{request}");
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains("authorization: bearer review-secret-token"),
                "{request}"
            );
            let body = r#"{"status":"ready"}"#;
            let response = format!(
                "HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .expect("write control response");
        });
        let url = format!("http://127.0.0.1:{port}");
        write_receipt(&url);
        let live = call_catalog_tool(
            "execution_review_status",
            json!({"state_root": root_text, "review_id": review_id}),
        );
        handle.join().expect("fake control server");
        let live_value = assert_structured_success(&live);
        assert_eq!(live_value["status"], "ready");
        assert_eq!(live_value["url"], format!("{url}/?key=page-key"));
        assert!(!live.to_string().contains("review-secret-token"));

        let invalid = call_catalog_tool(
            "execution_review_status",
            json!({"state_root": root_text, "review_id": "bad"}),
        );
        assert_eq!(invalid["result"]["isError"], true);
        assert!(invalid["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("review_id must be a 32-character review identifier"));
        let missing = call_catalog_tool(
            "execution_review_status",
            json!({"state_root": root_text, "review_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}),
        );
        assert_eq!(missing["result"]["isError"], true);
        assert!(missing["result"]["content"][0]["text"]
            .as_str()
            .expect("error")
            .contains("receipt.json"));
        let _ = std::fs::remove_dir_all(&state_root);
    }

    #[test]
    fn tools_call_rejects_unknown_parameters_for_every_catalog_tool() {
        let response = call_catalog_tool("operation_identity", json!({"bogus": 1}));
        assert!(response.get("error").is_none());
        assert_eq!(response["result"]["isError"], true);
        let text = response["result"]["content"][0]["text"]
            .as_str()
            .expect("error text");
        assert_eq!(
            text,
            format!(
                "operation_identity: unknown parameter bogus (parameters: expected_digest, include_catalog). {STALE_SKILL}"
            )
        );
        assert!(response["result"].get("structuredContent").is_none());

        let unwired = call_catalog_tool("task_doctor", json!({"path": "."}));
        assert!(unwired.get("error").is_none());
        assert_eq!(unwired["result"]["isError"], true);
        let unwired_text = unwired["result"]["content"][0]["text"]
            .as_str()
            .expect("error text");
        assert!(unwired_text.contains("task_doctor"));
        assert!(unwired_text.contains("not yet wired"));
        assert!(unwired["result"].get("structuredContent").is_none());
    }
}
