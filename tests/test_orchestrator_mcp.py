"""Tests for Orchestrator MCP integration."""
import pytest
from unittest.mock import Mock, patch, MagicMock

from core.orchestrator import Orchestrator, IntentType, Intent
from core.spectral_bands import SpectralRole
from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType


class TestOrchestratorMCPIntegration:
    """Tests for Orchestrator MCP tool integration."""

    def setup_method(self):
        self.orchestrator = Orchestrator()

    def test_get_mcp_context(self):
        """Test MCP context creation."""
        context = self.orchestrator._get_mcp_context(session_id="s1", user_id="u1")
        assert context["session_id"] == "s1"
        assert context["user_id"] == "u1"
        
        context = self.orchestrator._get_mcp_context(session_id="s1", user_id=None)
        assert context["session_id"] == "s1"
        assert context["user_id"] is None

    def test_should_query_memory_true(self):
        """Test should_query_memory returns True for historical queries."""
        intent = Intent(type=IntentType.VEGETATION, confidence=0.8, suggested_tool="ndvi")
        
        # Test with memory keywords
        assert self.orchestrator.should_query_memory(intent, "What was the NDVI from my previous analysis?") is True
        assert self.orchestrator.should_query_memory(intent, "Show me the past results") is True
        assert self.orchestrator.should_query_memory(intent, "Recall the last analysis") is True
        assert self.orchestrator.should_query_memory(intent, "What were the results before?") is True

    def test_should_query_memory_false(self):
        """Test should_query_memory returns False for non-historical queries."""
        intent = Intent(type=IntentType.VEGETATION, confidence=0.8, suggested_tool="ndvi")
        
        # Test without memory keywords
        assert self.orchestrator.should_query_memory(intent, "Calculate NDVI") is False
        assert self.orchestrator.should_query_memory(intent, "What is NDVI?") is False
        
        # Test with GENERAL_VLM intent
        intent_general = Intent(type=IntentType.GENERAL_VLM, confidence=0.5)
        assert self.orchestrator.should_query_memory(intent_general, "Describe this image") is False

    def test_should_query_memory_stats(self):
        """Test should_query_memory returns True for stats/history queries."""
        intent = Intent(type=IntentType.METADATA, confidence=0.8)
        
        assert self.orchestrator.should_query_memory(intent, "Show me session stats") is True
        assert self.orchestrator.should_query_memory(intent, "What is the history?") is True
        assert self.orchestrator.should_query_memory(intent, "Give me a summary") is True

    @patch("core.orchestrator.get_mcp_server")
    def test_query_graph_memory(self, mock_get_server):
        """Test query_graph_memory calls MCP tool."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {"session_id": "s1", "node_count": 5}
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        result = self.orchestrator.query_graph_memory(
            session_id="s1", user_id="u1", query_type="get_session_graph"
        )
        
        assert result["session_id"] == "s1"
        assert result["node_count"] == 5
        mock_server.execute_tool.assert_called_once()

    @patch("core.orchestrator.get_mcp_server")
    def test_query_graph_memory_error(self, mock_get_server):
        """Test query_graph_memory handles tool errors."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = False
        mock_result.error = "Graph Memory not available"
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        result = self.orchestrator.query_graph_memory(
            session_id="s1", user_id="u1", query_type="get_session_graph"
        )
        
        assert "error" in result
        assert result["error"] == "Graph Memory not available"

    @patch("core.orchestrator.get_mcp_server")
    def test_retrieve_analysis(self, mock_get_server):
        """Test retrieve_analysis calls MCP tool."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {"analyses": [{"id": "a1", "analysis_type": "ndvi"}]}
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        result = self.orchestrator.retrieve_analysis(
            session_id="s1", user_id="u1", query_type="get_analyses_for_session"
        )
        
        assert len(result["analyses"]) == 1
        assert result["analyses"][0]["analysis_type"] == "ndvi"

    @patch("core.orchestrator.get_mcp_server")
    def test_inspect_image(self, mock_get_server):
        """Test inspect_image calls MCP tool."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {"image": {"id": "img1", "width": 100}}
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        result = self.orchestrator.inspect_image(
            session_id="s1", user_id="u1", query_type="get_metadata"
        )
        
        assert result["image"]["id"] == "img1"

    @patch("core.orchestrator.get_mcp_server")
    def test_manage_session(self, mock_get_server):
        """Test manage_session calls MCP tool."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {"success": True, "session": {"id": "s1"}}
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        result = self.orchestrator.manage_session(
            user_id="u1", operation="create_session", session_name="Test"
        )
        
        assert result["success"] is True
        assert result["session"]["id"] == "s1"

    @patch("core.orchestrator.get_mcp_server")
    def test_route_request_needs_analysis(self, mock_get_server):
        """Test route_request for analysis request."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {"analysis": None}  # No existing result
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        metadata = {
            "bands": [
                {"index": 1, "name": "Red"},
                {"index": 2, "name": "Green"},
                {"index": 3, "name": "Blue"},
                {"index": 4, "name": "NIR"}
            ],
            "band_count": 4
        }
        
        result = self.orchestrator.route_request(
            query="Calculate NDVI",
            metadata=metadata,
            session_id="s1",
            user_id="u1"
        )
        
        assert result["intent"].type == IntentType.VEGETATION
        assert result["needs_analysis"] is True
        assert result["needs_memory"] is False  # "Calculate NDVI" is not a history query
        assert "tool_message" in result

    @patch("core.orchestrator.get_mcp_server")
    def test_route_request_needs_memory(self, mock_get_server):
        """Test route_request for memory query."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {"analyses": []}
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        metadata = {
            "bands": [
                {"index": 1, "name": "Red"},
                {"index": 2, "name": "Green"},
                {"index": 3, "name": "Blue"},
                {"index": 4, "name": "NIR"}
            ],
            "band_count": 4
        }
        
        result = self.orchestrator.route_request(
            query="What was the NDVI from my previous analysis?",
            metadata=metadata,
            session_id="s1",
            user_id="u1"
        )
        
        assert result["intent"].type == IntentType.VEGETATION
        assert result["needs_memory"] is True
        assert result["memory_data"] is not None

    @patch("core.orchestrator.get_mcp_server")
    def test_route_request_reuses_existing_analysis(self, mock_get_server):
        """Test route_request reuses existing completed analysis."""
        mock_server = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.data = {
            "analysis": {
                "id": "a1",
                "analysis_type": "ndvi",
                "status": "completed",
                "statistics": {"mean": 0.5}
            }
        }
        mock_server.execute_tool.return_value = mock_result
        mock_get_server.return_value = mock_server
        
        metadata = {
            "bands": [
                {"index": 1, "name": "Red"},
                {"index": 2, "name": "Green"},
                {"index": 3, "name": "Blue"},
                {"index": 4, "name": "NIR"}
            ],
            "band_count": 4
        }
        
        result = self.orchestrator.route_request(
            query="Calculate NDVI",
            metadata=metadata,
            session_id="s1",
            user_id="u1"
        )
        
        # Should reuse existing result
        assert result["needs_analysis"] is False
        assert result["analysis_result"] is not None
        assert result["analysis_result"]["analysis_type"] == "ndvi"

    def test_route_request_without_session(self):
        """Test route_request works without session (no memory/analysis)."""
        metadata = {
            "bands": [
                {"index": 1, "name": "Red"},
                {"index": 2, "name": "Green"},
                {"index": 3, "name": "Blue"},
                {"index": 4, "name": "NIR"}
            ],
            "band_count": 4
        }
        
        result = self.orchestrator.route_request(
            query="Calculate NDVI",
            metadata=metadata,
            session_id=None,
            user_id=None
        )
        
        assert result["intent"].type == IntentType.VEGETATION
        assert result["needs_analysis"] is True
        assert result["needs_memory"] is False
        assert result["memory_data"] is None
        assert result["analysis_result"] is None


class TestOrchestratorRouting:
    """Tests for request routing logic."""

    def setup_method(self):
        self.orchestrator = Orchestrator()

    def test_vegetation_routes_to_ndvi(self):
        """Test vegetation queries route to NDVI tool."""
        intent = self.orchestrator.classify_intent("Calculate NDVI", {
            "bands": [{"name": "Red"}, {"name": "NIR"}],
            "band_count": 4
        })
        assert intent.type == IntentType.VEGETATION
        assert intent.suggested_tool == "ndvi"

    def test_water_routes_to_ndwi(self):
        """Test water queries route to NDWI tool."""
        intent = self.orchestrator.classify_intent("Calculate NDWI", {
            "bands": [{"name": "Green"}, {"name": "NIR"}],
            "band_count": 4
        })
        assert intent.type == IntentType.WATER
        assert intent.suggested_tool == "ndwi"

    def test_general_vlm_no_tool(self):
        """Test general queries don't need tools."""
        intent = self.orchestrator.classify_intent("Describe this satellite image", {
            "bands": [{"name": "Red"}, {"name": "Green"}, {"name": "Blue"}],
            "band_count": 3
        })
        assert intent.type == IntentType.GENERAL_VLM
        assert intent.suggested_tool is None

    def test_metadata_query(self):
        """Test metadata queries are classified correctly."""
        intent = self.orchestrator.classify_intent("What are the image metadata?", {
            "band_count": 4
        })
        assert intent.type == IntentType.METADATA


if __name__ == "__main__":
    pytest.main([__file__, "-v"])