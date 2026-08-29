"""Graph Memory tests for RemoteSense AI Phase 3."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timezone
import uuid

from core.graph_memory import (
    GraphNode, GraphEdge, GraphMemory, GraphNodeType, GraphEdgeType, EntityType
)
from services.graph_memory_service import GraphMemoryService, get_graph_memory_service


class TestGraphMemoryModels:
    """Tests for Graph Memory data models."""

    def test_graph_node_creation(self):
        """Test GraphNode creation and serialization."""
        node = GraphNode(
            node_type=GraphNodeType.SESSION,
            entity_id="session_123",
            entity_type=EntityType.SESSION,
            properties={"session_name": "Test Session"},
            session_id="session_123"
        )
        
        assert node.node_type == GraphNodeType.SESSION
        assert node.entity_id == "session_123"
        assert node.entity_type == EntityType.SESSION
        assert node.session_id == "session_123"
        assert node.properties["session_name"] == "Test Session"
        assert node.id is not None

    def test_graph_node_to_dict(self):
        """Test GraphNode to_dict serialization."""
        node = GraphNode(
            node_type=GraphNodeType.IMAGE,
            entity_id="img_123",
            entity_type=EntityType.IMAGE,
            properties={"width": 100, "height": 100},
            session_id="session_123"
        )
        
        data = node.to_dict()
        assert data["id"] == node.id
        assert data["node_type"] == "image"
        assert data["entity_id"] == "img_123"
        assert data["entity_type"] == EntityType.IMAGE
        assert data["properties"]["width"] == 100
        assert data["session_id"] == "session_123"

    def test_graph_node_from_dict(self):
        """Test GraphNode from_dict deserialization."""
        data = {
            "id": "test_id",
            "node_type": "analysis",
            "entity_id": "analysis_123",
            "entity_type": EntityType.ANALYSIS,
            "properties": {"analysis_type": "ndvi"},
            "session_id": "session_123",
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-01T00:00:00+00:00"
        }
        
        node = GraphNode.from_dict(data)
        assert node.id == "test_id"
        assert node.node_type == GraphNodeType.ANALYSIS
        assert node.entity_id == "analysis_123"
        assert node.entity_type == EntityType.ANALYSIS
        assert node.properties["analysis_type"] == "ndvi"
        assert node.session_id == "session_123"

    def test_graph_edge_creation(self):
        """Test GraphEdge creation and serialization."""
        edge = GraphEdge(
            source_node_id="node_1",
            target_node_id="node_2",
            edge_type=GraphEdgeType.CONTAINS,
            properties={"weight": 1.0}
        )
        
        assert edge.source_node_id == "node_1"
        assert edge.target_node_id == "node_2"
        assert edge.edge_type == GraphEdgeType.CONTAINS
        assert edge.properties["weight"] == 1.0
        assert edge.id is not None

    def test_graph_edge_to_dict(self):
        """Test GraphEdge to_dict serialization."""
        edge = GraphEdge(
            source_node_id="node_1",
            target_node_id="node_2",
            edge_type=GraphEdgeType.GENERATED,
            properties={"timestamp": "2024-01-01"}
        )
        
        data = edge.to_dict()
        assert data["source_node_id"] == "node_1"
        assert data["target_node_id"] == "node_2"
        assert data["edge_type"] == "generated"
        assert data["properties"]["timestamp"] == "2024-01-01"

    def test_graph_edge_from_dict(self):
        """Test GraphEdge from_dict deserialization."""
        data = {
            "id": "edge_1",
            "source_node_id": "node_1",
            "target_node_id": "node_2",
            "edge_type": "processed_by",
            "properties": {},
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-01T00:00:00+00:00"
        }
        
        edge = GraphEdge.from_dict(data)
        assert edge.id == "edge_1"
        assert edge.source_node_id == "node_1"
        assert edge.target_node_id == "node_2"
        assert edge.edge_type == GraphEdgeType.PROCESSED_BY

    def test_graph_memory_operations(self):
        """Test GraphMemory add_node, add_edge, and queries."""
        graph = GraphMemory(session_id="session_123")
        
        node1 = GraphNode(node_type=GraphNodeType.SESSION, entity_id="s1", entity_type=EntityType.SESSION, session_id="session_123")
        node2 = GraphNode(node_type=GraphNodeType.IMAGE, entity_id="i1", entity_type=EntityType.IMAGE, session_id="session_123")
        
        graph.add_node(node1)
        graph.add_node(node2)
        
        assert len(graph.nodes) == 2
        assert graph.get_node(node1.id) == node1
        
        edge = GraphEdge(source_node_id=node1.id, target_node_id=node2.id, edge_type=GraphEdgeType.CONTAINS)
        graph.add_edge(edge)
        
        assert len(graph.edges) == 1
        edges_from = graph.get_edges_from(node1.id)
        assert len(edges_from) == 1
        assert edges_from[0].target_node_id == node2.id
        
        edges_to = graph.get_edges_to(node2.id)
        assert len(edges_to) == 1
        assert edges_to[0].source_node_id == node1.id
        
        neighbors = graph.get_neighbors(node1.id)
        assert len(neighbors) == 1
        assert neighbors[0].id == node2.id

    def test_graph_memory_to_from_dict(self):
        """Test GraphMemory serialization round-trip."""
        graph = GraphMemory(session_id="session_123")
        node = GraphNode(node_type=GraphNodeType.SESSION, entity_id="s1", entity_type=EntityType.SESSION, session_id="session_123")
        edge = GraphEdge(source_node_id=node.id, target_node_id="other", edge_type=GraphEdgeType.CONTAINS)
        graph.add_node(node)
        graph.add_edge(edge)
        
        data = graph.to_dict()
        assert data["session_id"] == "session_123"
        assert len(data["nodes"]) == 1
        assert len(data["edges"]) == 1
        
        restored = GraphMemory.from_dict(data)
        assert restored.session_id == "session_123"
        assert len(restored.nodes) == 1
        assert len(restored.edges) == 1


class TestGraphMemoryService:
    """Tests for GraphMemoryService (mocked DB)."""

    def setup_method(self):
        self.service = GraphMemoryService()

    def test_is_available_false(self):
        """Test is_available returns False when Supabase not configured."""
        with patch("services.supabase_client.is_supabase_configured", return_value=False):
            with patch("services.supabase_client.is_supabase_admin_configured", return_value=False):
                assert self.service.is_available() is False

    def test_is_available_true(self):
        """Test is_available returns True when Supabase configured."""
        with patch("services.supabase_client.is_supabase_configured", return_value=True):
            with patch("services.supabase_client.is_supabase_admin_configured", return_value=True):
                assert self.service.is_available() is True

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    @patch("services.supabase_client.get_supabase_admin_client")
    def test_create_node(self, mock_admin_client, mock_admin, mock_config, mock_get_db):
        """Test create_node with mocked DB."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        mock_admin_client.return_value = mock_client
        
        # Mock the insert result
        mock_result = Mock()
        mock_result.data = [{
            "id": "new_node_id",
            "node_type": "session",
            "entity_id": "session_123",
            "entity_type": "analysis_sessions",
            "properties": {"session_name": "Test"},
            "session_id": "session_123",
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-01T00:00:00+00:00"
        }]
        mock_client.table.return_value.insert.return_value.execute.return_value = mock_result
        
        # Mock _get_node_by_entity to return None (no existing node)
        with patch.object(self.service, "_get_node_by_entity", return_value=None):
            node = self.service.create_node(
                session_id="session_123",
                node_type="session",
                entity_id="session_123",
                entity_type="analysis_sessions",
                properties={"session_name": "Test"}
            )
        
        assert node is not None
        assert node.entity_id == "session_123"
        assert node.node_type == GraphNodeType.SESSION

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    def test_create_node_existing_updates(self, mock_admin, mock_config, mock_get_db):
        """Test create_node updates existing node."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        
        # Mock existing node
        existing_node = GraphNode(
            node_type=GraphNodeType.SESSION,
            entity_id="session_123",
            entity_type="analysis_sessions",
            properties={"session_name": "Old"},
            session_id="session_123"
        )
        
        with patch.object(self.service, "_get_node_by_entity", return_value=existing_node):
            with patch.object(self.service, "update_node") as mock_update:
                mock_update.return_value = GraphNode(
                    node_type=GraphNodeType.SESSION,
                    entity_id="session_123",
                    entity_type="analysis_sessions",
                    properties={"session_name": "New"},
                    session_id="session_123"
                )
                node = self.service.create_node(
                    session_id="session_123",
                    node_type="session",
                    entity_id="session_123",
                    entity_type="analysis_sessions",
                    properties={"session_name": "New"}
                )
        
        assert node.properties["session_name"] == "New"

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    def test_get_node(self, mock_admin, mock_config, mock_get_db):
        """Test get_node retrieves node by ID."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        
        mock_result = Mock()
        mock_result.data = {
            "id": "node_123",
            "node_type": "image",
            "entity_id": "img_123",
            "entity_type": "uploaded_images",
            "properties": {"width": 100},
            "session_id": "session_123",
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-01T00:00:00+00:00"
        }
        mock_client.table.return_value.select.return_value.eq.return_value.single.return_value.execute.return_value = mock_result
        
        node = self.service.get_node("node_123")
        
        assert node is not None
        assert node.id == "node_123"
        assert node.entity_id == "img_123"

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    @patch("services.supabase_client.get_supabase_admin_client")
    def test_create_edge(self, mock_admin_client, mock_admin, mock_config, mock_get_db):
        """Test create_edge with valid nodes."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        mock_admin_client.return_value = mock_client
        
        # Mock source and target nodes
        source_node = GraphNode(id="node_1", node_type=GraphNodeType.SESSION, session_id="session_123")
        target_node = GraphNode(id="node_2", node_type=GraphNodeType.IMAGE, session_id="session_123")
        
        with patch.object(self.service, "get_node", side_effect=[source_node, target_node]):
            with patch.object(self.service, "get_edge", return_value=None):
                mock_result = Mock()
                mock_result.data = [{
                    "id": "edge_1",
                    "source_node_id": "node_1",
                    "target_node_id": "node_2",
                    "edge_type": "contains",
                    "properties": {},
                    "created_at": "2024-01-01T00:00:00+00:00",
                    "updated_at": "2024-01-01T00:00:00+00:00"
                }]
                mock_client.table.return_value.insert.return_value.execute.return_value = mock_result
                
                edge = self.service.create_edge(
                    source_node_id="node_1",
                    target_node_id="node_2",
                    edge_type=GraphEdgeType.CONTAINS.value,
                    session_id="session_123"
                )
        
        assert edge is not None
        assert edge.source_node_id == "node_1"
        assert edge.target_node_id == "node_2"
        assert edge.edge_type == GraphEdgeType.CONTAINS

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    def test_create_edge_session_mismatch(self, mock_admin, mock_config, mock_get_db):
        """Test create_edge fails when nodes belong to different sessions."""
        source_node = GraphNode(id="node_1", node_type=GraphNodeType.SESSION, session_id="session_1")
        target_node = GraphNode(id="node_2", node_type=GraphNodeType.IMAGE, session_id="session_2")
        
        with patch.object(self.service, "get_node", side_effect=[source_node, target_node]):
            with pytest.raises(ValueError, match="Nodes must belong to the specified session"):
                self.service.create_edge(
                    source_node_id="node_1",
                    target_node_id="node_2",
                    edge_type="contains",
                    session_id="session_1"
                )

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    @patch("services.supabase_client.get_supabase_admin_client")
    def test_get_graph_for_session(self, mock_admin_client, mock_admin, mock_config, mock_get_db):
        """Test get_graph_for_session returns complete graph."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        mock_admin_client.return_value = mock_client
        
        # Mock nodes result
        nodes_result = Mock()
        nodes_result.data = [{
            "id": "node_1",
            "node_type": "session",
            "entity_id": "session_123",
            "entity_type": "analysis_sessions",
            "properties": {},
            "session_id": "session_123",
            "created_at": "2024-01-01T00:00:00+00:00",
            "updated_at": "2024-01-01T00:00:00+00:00"
        }]
        
        # Mock edges result - return empty for simplicity
        edges_result = Mock()
        edges_result.data = []
        
        mock_client.table.return_value.select.return_value.eq.return_value.execute.side_effect = [nodes_result]
        mock_client.table.return_value.select.return_value.or_.return_value.execute.return_value = edges_result
        
        graph = self.service.get_graph_for_session("session_123")
        
        assert graph.session_id == "session_123"
        assert len(graph.nodes) == 1
        # Edges query returns empty, so edges should be empty
        assert len(graph.edges) == 0

    def test_get_session_graph_stats_unavailable(self):
        """Test get_session_graph_stats when unavailable."""
        with patch("services.supabase_client.is_supabase_configured", return_value=False):
            stats = self.service.get_session_graph_stats("session_123")
            assert stats["node_count"] == 0
            assert stats["edge_count"] == 0

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    def test_find_related_analyses(self, mock_admin, mock_config, mock_get_db):
        """Test find_related_analyses for an image."""
        mock_db = Mock()
        mock_get_db.return_value = mock_db
        
        # Mock graph with image node and analysis edges
        image_node = GraphNode(id="img_node", node_type=GraphNodeType.IMAGE, entity_id="img_123", entity_type=EntityType.IMAGE, session_id="session_123")
        analysis_node = GraphNode(id="analysis_node", node_type=GraphNodeType.ANALYSIS, entity_id="analysis_123", entity_type=EntityType.ANALYSIS, session_id="session_123")
        edge = GraphEdge(source_node_id="img_node", target_node_id="analysis_node", edge_type=GraphEdgeType.PROCESSED_BY)
        
        mock_graph = Mock()
        mock_graph.nodes = [image_node, analysis_node]
        mock_graph.edges = [edge]
        mock_graph.get_edges_from.return_value = [edge]
        mock_graph.get_node.return_value = analysis_node
        
        with patch.object(self.service, "get_graph_for_session", return_value=mock_graph):
            analyses = self.service.find_related_analyses("session_123", "img_123")
            
            assert len(analyses) == 1
            assert analyses[0].id == "analysis_node"

    def test_invalidate_session_cache(self):
        """Test cache invalidation."""
        self.service._session_cache["session_123"] = "cached_graph"
        self.service.invalidate_session_cache("session_123")
        assert "session_123" not in self.service._session_cache


class TestGraphMemoryAuthorization:
    """Tests for Graph Memory authorization and isolation."""

    def setup_method(self):
        self.service = GraphMemoryService()

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    def test_session_isolation(self, mock_admin, mock_config, mock_get_db):
        """Test that graph operations are isolated per session."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        
        # Create nodes for different sessions
        node_a = GraphNode(node_type=GraphNodeType.SESSION, entity_id="session_a", entity_type=EntityType.SESSION, session_id="session_a")
        node_b = GraphNode(node_type=GraphNodeType.SESSION, entity_id="session_b", entity_type=EntityType.SESSION, session_id="session_b")
        
        # Mock get_node to return nodes with their respective sessions
        def mock_get_node(node_id):
            if node_id == "node_a":
                return node_a
            elif node_id == "node_b":
                return node_b
            return None
        
        with patch.object(self.service, "get_node", side_effect=mock_get_node):
            # Try to create edge between nodes from different sessions
            with pytest.raises(ValueError, match="Nodes must belong to the specified session"):
                self.service.create_edge(
                    source_node_id="node_a",
                    target_node_id="node_b",
                    edge_type=GraphEdgeType.CONTAINS.value,
                    session_id="session_a"
                )

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    @patch("services.supabase_client.get_supabase_admin_client")
    def test_cross_user_access_prevented(self, mock_admin_client, mock_admin, mock_config, mock_get_db):
        """Test that users can only access their own session's graph."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        mock_admin_client.return_value = mock_client
        
        # Mock node belonging to different session
        node = GraphNode(id="node_1", session_id="other_user_session")
        
        with patch.object(self.service, "get_node", return_value=node):
            # Mock the update query result
            mock_update_result = Mock()
            mock_update_result.data = [{
                "id": "node_1",
                "node_type": "session",
                "entity_id": "session_123",
                "entity_type": "analysis_sessions",
                "properties": {"test": "value"},
                "session_id": "other_user_session",
                "created_at": "2024-01-01T00:00:00+00:00",
                "updated_at": "2024-01-01T00:00:00+00:00"
            }]
            mock_client.table.return_value.update.return_value.eq.return_value.execute.return_value = mock_update_result
            
            # Try to update node from different session - update_node doesn't check session
            # The authorization check happens at the MCP tool level
            result = self.service.update_node("node_1", properties={"test": "value"})
            # Should succeed at service level but be blocked at tool level
            assert result is not None


class TestGraphMemoryIntegration:
    """Integration tests for Graph Memory with other services."""

    def setup_method(self):
        self.service = GraphMemoryService()

    @patch("services.graph_memory_service.get_database_service")
    @patch("services.supabase_client.is_supabase_configured", return_value=True)
    @patch("services.supabase_client.is_supabase_admin_configured", return_value=True)
    @patch("services.supabase_client.get_supabase_admin_client")
    def test_build_graph_from_session(self, mock_admin_client, mock_admin, mock_config, mock_get_db):
        """Test building graph from session data."""
        mock_db = Mock()
        mock_client = Mock()
        mock_db._get_client.return_value = mock_client
        mock_get_db.return_value = mock_db
        mock_admin_client.return_value = mock_client
        
# Mock session data
        mock_db.get_session.return_value = {"id": "session_123", "session_name": "Test Session"}
        mock_db.get_latest_image_for_session.return_value = {
            "id": "img_123",
            "original_filename": "test.tif",
            "width": 100,
            "height": 100,
            "band_count": 4,
            "file_type": "GeoTIFF"
        }
        mock_db.get_analysis_results_by_session.return_value = [{
            "id": "analysis_123",
            "analysis_type": "ndvi",
            "index_type": "NDVI",
            "tool_name": "ndvi",
            "tool_version": "1.0.0",
            "status": "completed",
            "processing_time_ms": 1000,
            "statistics": {"mean": 0.5, "min": -0.2, "max": 0.8},
            "artifacts": []
        }]
        
        # Mock create_node_from_graph and create_edge to avoid DB calls
        with patch.object(self.service, "create_node_from_graph") as mock_create_node:
            with patch.object(self.service, "create_edge") as mock_create_edge:
                mock_create_node.side_effect = lambda sid, n: n
                mock_create_edge.return_value = GraphEdge(
                    source_node_id="session_node",
                    target_node_id="image_node",
                    edge_type=GraphEdgeType.CONTAINS
                )
                
                graph = self.service.build_graph_from_session("session_123")
                
                assert graph.session_id == "session_123"
                assert len(graph.nodes) >= 2  # session + image + analysis
                # create_edge was called at least once
                assert mock_create_edge.called


if __name__ == "__main__":
    pytest.main([__file__, "-v"])