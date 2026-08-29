"""MCP (Model Context Protocol) tool definitions and server for RemoteSense AI Phase 3."""
import json
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class MCPToolCategory(Enum):
    """Categories of MCP tools."""
    GRAPH_MEMORY = "graph_memory"
    ANALYSIS_RETRIEVAL = "analysis_retrieval"
    SESSION_MANAGEMENT = "session_management"
    IMAGE_INSPECTION = "image_inspection"
    SCIENTIFIC_COMPUTATION = "scientific_computation"


@dataclass
class MCPToolSchema:
    """Schema definition for an MCP tool."""
    name: str
    description: str
    input_schema: Dict[str, Any]
    category: MCPToolCategory
    requires_auth: bool = True
    requires_session: bool = True


@dataclass
class MCPToolResult:
    """Result of an MCP tool execution."""
    success: bool
    data: Any = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class MCPTool:
    """Base class for MCP tools."""
    
    def __init__(self, schema: MCPToolSchema):
        self.schema = schema
    
    def validate_input(self, input_data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate input against the tool's schema."""
        required_fields = self.schema.input_schema.get("required", [])
        for field in required_fields:
            if field not in input_data:
                return False, f"Missing required field: {field}"
        
        properties = self.schema.input_schema.get("properties", {})
        for field, value in input_data.items():
            if field in properties:
                field_schema = properties[field]
                expected_type = field_schema.get("type")
                if expected_type and not self._check_type(value, expected_type):
                    return False, f"Field '{field}' must be of type {expected_type}"
        
        return True, None
    
    def _check_type(self, value: Any, expected_type: str) -> bool:
        """Check if value matches expected JSON schema type."""
        type_map = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        expected = type_map.get(expected_type)
        if expected is None:
            return True
        return isinstance(value, expected)
    
    def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> MCPToolResult:
        """Execute the tool with validated input."""
        valid, error = self.validate_input(input_data)
        if not valid:
            return MCPToolResult(success=False, error=error)
        
        try:
            result = self._execute(input_data, context)
            return MCPToolResult(success=True, data=result)
        except Exception as e:
            logger.error(f"Tool {self.schema.name} failed: {e}")
            return MCPToolResult(success=False, error=str(e))
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Any:
        """Override in subclasses."""
        raise NotImplementedError


class MCPServer:
    """MCP Server for managing and executing tools with authorization."""
    
    def __init__(self):
        self.tools: Dict[str, MCPTool] = {}
        self.categories: Dict[MCPToolCategory, List[str]] = {
            cat: [] for cat in MCPToolCategory
        }
    
    def register_tool(self, tool: MCPTool) -> None:
        """Register a tool with the server."""
        if tool.schema.name in self.tools:
            raise ValueError(f"Tool {tool.schema.name} already registered")
        
        self.tools[tool.schema.name] = tool
        self.categories[tool.schema.category].append(tool.schema.name)
        logger.info(f"Registered MCP tool: {tool.schema.name} ({tool.schema.category.value})")
    
    def get_tool(self, name: str) -> Optional[MCPTool]:
        """Get a tool by name."""
        return self.tools.get(name)
    
    def list_tools(self, category: Optional[MCPToolCategory] = None) -> List[MCPToolSchema]:
        """List available tools, optionally filtered by category."""
        if category:
            return [self.tools[name].schema for name in self.categories.get(category, [])]
        return [tool.schema for tool in self.tools.values()]
    
    def execute_tool(
        self, 
        name: str, 
        input_data: Dict[str, Any], 
        context: Dict[str, Any]
    ) -> MCPToolResult:
        """
        Execute a tool with authorization checks.
        
        Args:
            name: Tool name
            input_data: Tool input data
            context: Execution context (must include session_id, user_id)
        
        Returns:
            MCPToolResult
        """
        tool = self.tools.get(name)
        if not tool:
            return MCPToolResult(success=False, error=f"Tool not found: {name}")
        
        # Authorization checks
        if tool.schema.requires_session and not context.get("session_id"):
            return MCPToolResult(success=False, error="Session ID required")
        
        if tool.schema.requires_auth and not context.get("user_id"):
            return MCPToolResult(success=False, error="Authentication required")
        
        # Execute tool
        return tool.execute(input_data, context)
    
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Get JSON schema representations of all tools."""
        return [
            {
                "name": tool.schema.name,
                "description": tool.schema.description,
                "input_schema": tool.schema.input_schema,
                "category": tool.schema.category.value,
                "requires_auth": tool.schema.requires_auth,
                "requires_session": tool.schema.requires_session,
            }
            for tool in self.tools.values()
        ]


# Singleton instance
_mcp_server: Optional["MCPServer"] = None


def get_mcp_server() -> "MCPServer":
    """Get the MCP server singleton."""
    global _mcp_server
    if _mcp_server is None:
        _mcp_server = MCPServer()
    return _mcp_server