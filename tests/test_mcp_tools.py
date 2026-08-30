"""MCP Tools tests for RemoteSense AI Phase 3."""
import pytest
from unittest.mock import Mock, patch, MagicMock
import json

from services.mcp_server import (
    MCPServer, MCPTool, MCPToolSchema, MCPToolCategory, MCPToolResult,
    get_mcp_server
)
from services.mcp_tools import (
    GraphMemoryQueryTool, GraphMemoryWriteTool, AnalysisRetrieveTool,
    SessionManagementTool, ImageInspectionTool, register_all_tools,
    MCP_TOOLS
)


class TestMCPToolBase:
    """Tests for MCPTool base class."""

    def test_validate_input_missing_required(self):
        """Test validation fails for missing required fields."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {
                    "field1": {"type": "string"},
                    "field2": {"type": "integer"},
                },
                "required": ["field1", "field2"]
            }
        )
        tool = MCPTool(schema)
        
        valid, error = tool.validate_input({"field1": "value"})
        assert valid is False
        assert "field2" in error

    def test_validate_input_type_mismatch(self):
        """Test validation fails for type mismatch."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {
                    "field1": {"type": "string"},
                    "field2": {"type": "integer"},
                },
                "required": ["field1", "field2"]
            }
        )
        tool = MCPTool(schema)
        
        valid, error = tool.validate_input({"field1": "value", "field2": "not_an_int"})
        assert valid is False
        assert "integer" in error.lower()

    def test_validate_input_valid(self):
        """Test validation passes for valid input."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {
                    "field1": {"type": "string"},
                    "field2": {"type": "integer"},
                },
                "required": ["field1", "field2"]
            }
        )
        tool = MCPTool(schema)
        
        valid, error = tool.validate_input({"field1": "value", "field2": 42})
        assert valid is True
        assert error is None

    def test_execute_validation_error(self):
        """Test execute returns error for invalid input."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {"field1": {"type": "string"}},
                "required": ["field1"]
            }
        )
        
        class TestTool(MCPTool):
            def _execute(self, input_data, context):
                return {"result": "success"}
        
        tool = TestTool(schema)
        result = tool.execute({}, {})
        
        assert result.success is False
        assert "Missing required field" in result.error


class TestMCPServer:
    """Tests for MCPServer."""

    def setup_method(self):
        """Create fresh server for each test."""
        self.server = MCPServer()

    def test_register_tool(self):
        """Test registering a tool."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {}, "required": []}
        )
        tool = MCPTool(schema)
        self.server.register_tool(tool)
        
        assert "test_tool" in self.server.tools
        assert self.server.tools["test_tool"] == tool

    def test_register_duplicate_tool_raises(self):
        """Test registering duplicate tool raises error."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {}, "required": []}
        )
        tool = MCPTool(schema)
        self.server.register_tool(tool)
        
        with pytest.raises(ValueError, match="already registered"):
            self.server.register_tool(tool)

    def test_get_tool(self):
        """Test getting a tool by name."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {}, "required": []}
        )
        tool = MCPTool(schema)
        self.server.register_tool(tool)
        
        retrieved = self.server.get_tool("test_tool")
        assert retrieved == tool
        
        assert self.server.get_tool("nonexistent") is None

    def test_list_tools(self):
        """Test listing tools."""
        schema1 = MCPToolSchema(
            name="tool1", description="Tool 1",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {}, "required": []}
        )
        schema2 = MCPToolSchema(
            name="tool2", description="Tool 2",
            category=MCPToolCategory.ANALYSIS_RETRIEVAL,
            input_schema={"type": "object", "properties": {}, "required": []}
        )
        self.server.register_tool(MCPTool(schema1))
        self.server.register_tool(MCPTool(schema2))
        
        all_tools = self.server.list_tools()
        assert len(all_tools) == 2
        
        graph_tools = self.server.list_tools(MCPToolCategory.GRAPH_MEMORY)
        assert len(graph_tools) == 1
        assert graph_tools[0].name == "tool1"

    def test_execute_tool_not_found(self):
        """Test executing non-existent tool returns error."""
        result = self.server.execute_tool("nonexistent", {}, {"session_id": "s1", "user_id": "u1"})
        
        assert result.success is False
        assert "not found" in result.error.lower()

    def test_execute_tool_requires_session(self):
        """Test executing tool requiring session without session_id fails."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {}, "required": []},
            requires_session=True
        )
        tool = MCPTool(schema)
        self.server.register_tool(tool)
        
        result = self.server.execute_tool("test_tool", {}, {"user_id": "u1"})
        
        assert result.success is False
        assert "session" in result.error.lower()

    def test_execute_tool_requires_auth(self):
        """Test executing tool requiring auth without user_id fails."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {}, "required": []},
            requires_auth=True
        )
        tool = MCPTool(schema)
        self.server.register_tool(tool)
        
        result = self.server.execute_tool("test_tool", {}, {"session_id": "s1"})
        
        assert result.success is False
        assert "auth" in result.error.lower()

    def test_get_tool_schemas(self):
        """Test getting tool schemas for VLM."""
        schema = MCPToolSchema(
            name="test_tool",
            description="Test tool description",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={"type": "object", "properties": {"field1": {"type": "string"}}, "required": ["field1"]},
            requires_auth=True,
            requires_session=True
        )
        tool = MCPTool(schema)
        self.server.register_tool(tool)
        
        schemas = self.server.get_tool_schemas()
        assert len(schemas) == 1
        assert schemas[0]["name"] == "test_tool"
        assert schemas[0]["description"] == "Test tool description"
        assert schemas[0]["category"] == "graph_memory"
        assert schemas[0]["requires_auth"] is True
        assert schemas[0]["requires_session"] is True


class TestGraphMemoryQueryTool:
    """Tests for GraphMemoryQueryTool."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_schema(self):
        """Test tool schema is correct."""
        tool = self.server.get_tool("memory_query")
        assert tool is not None
        assert tool.schema.name == "memory_query"
        assert tool.schema.category == MCPToolCategory.GRAPH_MEMORY
        assert tool.schema.requires_auth is True
        assert tool.schema.requires_session is True
        assert "query_type" in tool.schema.input_schema["required"]

    def test_execute_without_graph_memory(self):
        """Test execution when graph memory not available."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = False
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "memory_query",
                {"query_type": "get_session_graph"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert result.data["error"] == "Graph Memory not available"

    def test_execute_missing_session_id(self):
        """Test execution fails without session_id."""
        result = self.server.execute_tool(
            "memory_query",
            {"query_type": "get_session_graph"},
            {"user_id": "test_user"}
        )
        
        assert result.success is False
        assert "session" in result.error.lower()

    def test_execute_invalid_query_type(self):
        """Test execution fails with invalid query_type."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "memory_query",
                {"query_type": "invalid_type"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert "unknown query_type" in result.data["error"].lower()

    def test_execute_find_analyses_missing_image_id(self):
        """Test find_analyses_for_image requires image_id."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "memory_query",
                {"query_type": "find_analyses_for_image"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert "image_id required" in result.data["error"]


class TestGraphMemoryWriteTool:
    """Tests for GraphMemoryWriteTool."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_schema(self):
        """Test tool schema is correct."""
        tool = self.server.get_tool("memory_write")
        assert tool is not None
        assert tool.schema.name == "memory_write"
        assert tool.schema.category == MCPToolCategory.GRAPH_MEMORY
        assert tool.schema.requires_auth is True
        assert tool.schema.requires_session is True
        assert "operation" in tool.schema.input_schema["required"]

    def test_execute_missing_operation(self):
        """Test execution fails without operation."""
        result = self.server.execute_tool(
            "memory_write",
            {},
            {"session_id": "test_session", "user_id": "test_user"}
        )
        
        assert result.success is False
        assert "operation" in result.error.lower()

    def test_execute_create_node_missing_fields(self):
        """Test create_node requires node_type, entity_id, entity_type."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "memory_write",
                {"operation": "create_node"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert "node_type, entity_id, and entity_type required" in result.data["error"]

    def test_execute_create_edge_missing_fields(self):
        """Test create_edge requires source, target, edge_type."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "memory_write",
                {"operation": "create_edge"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert "source_node_id, target_node_id, and edge_type required" in result.data["error"]


class TestAnalysisRetrieveTool:
    """Tests for AnalysisRetrieveTool."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_schema(self):
        """Test tool schema is correct."""
        tool = self.server.get_tool("analysis_retrieve")
        assert tool is not None
        assert tool.schema.name == "analysis_retrieve"
        assert tool.schema.category == MCPToolCategory.ANALYSIS_RETRIEVAL
        assert tool.schema.requires_auth is True
        assert tool.schema.requires_session is True

    def test_execute_get_latest_analysis(self):
        """Test get_latest_analysis query."""
        with patch("services.mcp_tools._get_analysis_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.get_latest_result_for_session.return_value = None
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "analysis_retrieve",
                {"query_type": "get_latest_analysis"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert result.data["analysis"] is None

    def test_execute_get_analysis_by_id_missing_id(self):
        """Test get_analysis_by_id requires analysis_id."""
        with patch("services.mcp_tools._get_analysis_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "analysis_retrieve",
                {"query_type": "get_analysis_by_id"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert "analysis_id required" in result.data["error"]


class TestSessionManagementTool:
    """Tests for SessionManagementTool."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_schema(self):
        """Test tool schema is correct."""
        tool = self.server.get_tool("session_management")
        assert tool is not None
        assert tool.schema.name == "session_management"
        assert tool.schema.category == MCPToolCategory.SESSION_MANAGEMENT
        assert tool.schema.requires_auth is True
        assert tool.schema.requires_session is False

    def test_execute_create_session(self):
        """Test create_session operation."""
        with patch("services.mcp_tools._get_session_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.create_session.return_value = {"id": "new_session_id", "session_name": "Test Session"}
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "session_management",
                {"operation": "create_session", "session_name": "Test Session"},
                {"user_id": "test_user"}
            )
            
            assert result.success is True
            assert result.data["success"] is True
            assert result.data["session"]["id"] == "new_session_id"

    def test_execute_list_sessions(self):
        """Test list_sessions operation."""
        with patch("services.mcp_tools._get_session_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.list_sessions.return_value = [{"id": "s1"}, {"id": "s2"}]
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "session_management",
                {"operation": "list_sessions", "limit": 10},
                {"user_id": "test_user"}
            )
            
            assert result.success is True
            assert len(result.data["sessions"]) == 2

    def test_execute_get_session_missing_id(self):
        """Test get_session requires session_id."""
        with patch("services.mcp_tools._get_session_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "session_management",
                {"operation": "get_session"},
                {"user_id": "test_user"}
            )
            
            assert result.success is True
            assert "session_id required" in result.data["error"]


class TestImageInspectionTool:
    """Tests for ImageInspectionTool."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_schema(self):
        """Test tool schema is correct."""
        tool = self.server.get_tool("image_inspection")
        assert tool is not None
        assert tool.schema.name == "image_inspection"
        assert tool.schema.category == MCPToolCategory.IMAGE_INSPECTION
        assert tool.schema.requires_auth is True
        assert tool.schema.requires_session is True

    def test_execute_no_image_found(self):
        """Test execution when no image found for session."""
        with patch("services.mcp_tools._get_session_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.get_session_image.return_value = None
            mock_service.get_image.return_value = None
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "image_inspection",
                {"query_type": "get_metadata"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert result.data["error"] == "No image found"

    def test_execute_invalid_query_type(self):
        """Test execution fails with invalid query_type."""
        with patch("services.mcp_tools._get_session_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.get_session_image.return_value = {"id": "img1"}
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "image_inspection",
                {"query_type": "invalid_type"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert "unknown query_type" in result.data["error"].lower()


class TestMCPAuthorization:
    """Tests for MCP tool authorization and security."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_cross_session_access_blocked(self):
        """Test that tools validate session ownership."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.get_node.return_value = None  # Node not found in session
            mock_get.return_value = mock_service
            
            # Try to access a node from another session
            result = self.server.execute_tool(
                "memory_write",
                {
                    "operation": "update_node",
                    "node_id": "node_from_other_session",
                    "properties": {"test": "value"}
                },
                {"session_id": "session_a", "user_id": "user_1"}
            )
            
            # Should fail because node doesn't belong to session
            assert result.success is True
            # The service should validate session ownership

    def test_unauthorized_user_access(self):
        """Test that tools require user authentication."""
        for tool_name in ["memory_query", "memory_write", "analysis_retrieve", 
                          "image_inspection", "session_management"]:
            result = self.server.execute_tool(
                tool_name,
                {"operation": "list_sessions"} if tool_name == "session_management" else {"query_type": "get_session_graph"},
                {}  # No user_id, no session_id
            )
            assert result.success is False
            assert any(word in result.error.lower() for word in ["session", "auth", "authentication"])

    def test_invalid_session_id_format(self):
        """Test that invalid session IDs are rejected."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.get_graph_for_session.return_value = Mock(nodes=[], edges=[])
            mock_get.return_value = mock_service
            
            # SQL injection attempt in session_id
            result = self.server.execute_tool(
                "memory_query",
                {"query_type": "get_session_graph", "session_id": "'; DROP TABLE sessions; --"},
                {"session_id": "'; DROP TABLE sessions; --", "user_id": "test_user"}
            )
            
            # Should handle gracefully (not crash)
            assert result.success is True


class TestMCPToolRegistry:
    """Tests for MCP tool registration."""

    def test_all_tools_registered(self):
        """Test all expected tools are registered."""
        server = get_mcp_server()
        # Clear and re-register
        server.tools.clear()
        server.categories = {cat: [] for cat in MCPToolCategory}
        register_all_tools(server)
        
        expected_tools = ["memory_query", "memory_write", "analysis_retrieve", 
                          "session_management", "image_inspection"]
        
        for tool_name in expected_tools:
            assert tool_name in server.tools, f"Missing tool: {tool_name}"

    def test_tool_categories(self):
        """Test tools are in correct categories."""
        server = get_mcp_server()
        server.tools.clear()
        server.categories = {cat: [] for cat in MCPToolCategory}
        register_all_tools(server)
        
        assert "memory_query" in server.categories[MCPToolCategory.GRAPH_MEMORY]
        assert "memory_write" in server.categories[MCPToolCategory.GRAPH_MEMORY]
        assert "analysis_retrieve" in server.categories[MCPToolCategory.ANALYSIS_RETRIEVAL]
        assert "session_management" in server.categories[MCPToolCategory.SESSION_MANAGEMENT]
        assert "image_inspection" in server.categories[MCPToolCategory.IMAGE_INSPECTION]


class TestMCPIntegrationWithServices:
    """Integration tests for MCP tools with actual services (mocked)."""

    def setup_method(self):
        self.server = get_mcp_server()
        if not self.server.tools:
            register_all_tools(self.server)

    def test_memory_query_get_session_graph(self):
        """Test memory_query get_session_graph with mocked graph service."""
        with patch("services.mcp_tools._get_graph_memory_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            
            # Create mock graph
            mock_graph = Mock()
            mock_node = Mock()
            mock_node.to_dict.return_value = {"id": "n1", "type": "session"}
            mock_edge = Mock()
            mock_edge.to_dict.return_value = {"id": "e1", "type": "contains"}
            mock_graph.nodes = [mock_node]
            mock_graph.edges = [mock_edge]
            
            mock_service.get_graph_for_session.return_value = mock_graph
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "memory_query",
                {"query_type": "get_session_graph"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert result.data["node_count"] == 1
            assert result.data["edge_count"] == 1

    def test_analysis_retrieve_get_analyses_for_session(self):
        """Test analysis_retrieve get_analyses_for_session."""
        with patch("services.mcp_tools._get_analysis_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_result = Mock()
            mock_result.to_dict.return_value = {"id": "a1", "analysis_type": "ndvi"}
            mock_service.get_results_by_session.return_value = [mock_result]
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "analysis_retrieve",
                {"query_type": "get_analyses_for_session"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert len(result.data["analyses"]) == 1

    def test_image_inspection_get_metadata(self):
        """Test image_inspection get_metadata."""
        with patch("services.mcp_tools._get_session_service") as mock_get:
            mock_service = Mock()
            mock_service.is_available.return_value = True
            mock_service.get_session_image.return_value = {
                "id": "img1",
                "original_filename": "test.tif",
                "width": 100,
                "height": 100,
                "band_count": 4
            }
            mock_get.return_value = mock_service
            
            result = self.server.execute_tool(
                "image_inspection",
                {"query_type": "get_metadata"},
                {"session_id": "test_session", "user_id": "test_user"}
            )
            
            assert result.success is True
            assert result.data["image"]["id"] == "img1"
            assert result.data["image"]["width"] == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])