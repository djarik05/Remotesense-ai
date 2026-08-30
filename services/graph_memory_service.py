"""Graph Memory Service for managing analytical knowledge graph operations."""
import logging
from typing import Dict, Any, List, Optional, Tuple, Set
from datetime import datetime, timezone
import uuid

from services.database_service import get_database_service
from services.supabase_client import is_supabase_admin_configured
from core.graph_memory import (
    GraphNode,
    GraphEdge,
    GraphMemory,
    GraphNodeType,
    GraphEdgeType,
    EntityType,
    get_inverse_edge_type,
)

logger = logging.getLogger(__name__)


class GraphMemoryService:
    """Service for managing analytical knowledge graph operations with Supabase persistence."""
    
    def __init__(self):
        self.db = get_database_service()
        self._session_cache: dict = {}  # session_id -> GraphMemory cache
    
    def is_available(self) -> bool:
        """Check if Graph Memory persistence is available."""
        from services.supabase_client import is_supabase_configured, is_supabase_admin_configured
        return is_supabase_configured() and is_supabase_admin_configured()
    
    def _get_client(self):
        """Get Supabase admin client."""
        from services.supabase_client import get_supabase_admin_client
        return get_supabase_admin_client()
    
    # ==================== Node Operations ====================
    
    def create_node(
        self,
        session_id: str,
        node_type: str,
        entity_id: str,
        entity_type: str,
        properties: Dict[str, Any] = None,
        graph_node_type: str = "observation"
    ) -> GraphNode:
        """
        Create a new graph node.
        
        Args:
            session_id: Session this node belongs to
            node_type: Type of node (session, image, analysis, result, artifact, observation, etc.)
            entity_id: ID of the referenced entity in primary tables
            entity_type: Table name of the referenced entity (e.g., 'analysis_results', 'uploaded_images')
            properties: Additional properties for the node
            graph_node_type: Type of graph node (session, image, analysis, result, artifact, observation, etc.)
        
        Returns:
            Created GraphNode
        """
        if not self.is_available():
            raise RuntimeError("Graph Memory persistence not configured")
        
        db = get_database_service()
        
        # Check if node already exists for this entity
        existing = self._get_node_by_entity(session_id, entity_type, entity_id)
        if existing:
            # Update existing node
            return self.update_node(existing.id, properties=properties)
        
        # Convert graph_node_type string to GraphNodeType enum
        try:
            gn_type = GraphNodeType(graph_node_type)
        except ValueError:
            gn_type = GraphNodeType.OBSERVATION
        
        node = GraphNode(
            node_type=gn_type,
            entity_id=entity_id,
            entity_type=entity_type,
            properties=properties or {},
            session_id=session_id
        )
        
        # Persist to database
        client = self._get_client()
        
        data = node.to_dict()
        # Convert datetime to ISO format for storage
        data["created_at"] = node.created_at.isoformat()
        data["updated_at"] = node.updated_at.isoformat()
        
        result = client.table("graph_nodes").insert(data).execute()
        if not result.data:
            raise RuntimeError("Failed to create graph node")
        
        created_node = GraphNode.from_dict(result.data[0])
        logger.info(f"Created graph node: {created_node.id} (type: {graph_node_type}, entity: {entity_type}/{entity_id})")
        return created_node
    
    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Get a graph node by ID."""
        if not self.is_available():
            return None
        
        db = get_database_service()
        client = db._get_client()
        
        result = client.table("graph_nodes").select("*").eq("id", node_id).single().execute()
        if not result.data:
            return None
        
        return GraphNode.from_dict(result.data)
    
    def get_node_by_entity(self, session_id: str, entity_type: str, entity_id: str) -> Optional[GraphNode]:
        """Get a node by its referenced entity."""
        if not self.is_available():
            return None
        
        db = get_database_service()
        client = db._get_client()
        
        result = client.table("graph_nodes").select("*").eq("session_id", session_id).eq("entity_type", entity_type).eq("entity_id", entity_id).single().execute()
        if not result.data:
            return None
        
        return GraphNode.from_dict(result.data)
    
    def _get_node_by_entity(self, session_id: str, entity_type: str, entity_id: str) -> Optional[GraphNode]:
        """Internal method to get node by entity (used internally)."""
        return self.get_node_by_entity(session_id, entity_type, entity_id)
    
    def update_node(self, node_id: str, properties: Dict[str, Any] = None, properties_merge: bool = True) -> Optional[GraphNode]:
        """Update a graph node."""
        if not self.is_available():
            return None
        
        db = get_database_service()
        client = db._get_client()
        
        # Get current node
        current = self.get_node(node_id)
        if not current:
            return None
        
        # Merge properties
        new_properties = current.properties.copy()
        if properties:
            if properties_merge:
                new_properties.update(properties)
            else:
                new_properties = properties
        
        current.properties = new_properties
        current.updated_at = datetime.now(timezone.utc)
        
        data = current.to_dict()
        data["updated_at"] = current.updated_at.isoformat()
        data["properties"] = new_properties
        
        result = db._get_client().table("graph_nodes").update(data).eq("id", node_id).execute()
        if not result.data:
            return None
        
        return GraphNode.from_dict(result.data[0])
    
    def delete_node(self, node_id: str) -> bool:
        """Delete a graph node and all its edges."""
        if not self.is_available():
            return False
        
        db = get_database_service()
        client = db._get_client()
        
        # Delete edges first
        client.table("graph_edges").delete().or_(f"source_node_id.eq.{node_id},target_node_id.eq.{node_id}").execute()
        
        # Delete node
        result = client.table("graph_nodes").delete().eq("id", node_id).execute()
        return bool(result.data)
    
    # ==================== Edge Operations ====================
    
    def create_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        edge_type: str,
        properties: Dict[str, Any] = None,
        session_id: str = ""
    ) -> GraphEdge:
        """
        Create a relationship edge between two nodes.
        
        Args:
            source_node_id: Source node ID
            target_node_id: Target node ID
            edge_type: Type of relationship
            properties: Additional properties for the edge
            session_id: Session ID for isolation
        
        Returns:
            Created GraphEdge
        """
        if not self.is_available():
            raise RuntimeError("Graph Memory persistence not configured")
        
        # Verify both nodes exist and belong to the same session (if session_id provided)
        source = self.get_node(source_node_id)
        target = self.get_node(target_node_id)
        
        if not source or not target:
            raise ValueError("Source or target node not found")
        
        if session_id and (source.session_id != session_id or target.session_id != session_id):
            raise ValueError("Nodes must belong to the specified session")
        
        # Check for duplicate edge
        existing = self.get_edge(source_node_id, target_node_id, edge_type)
        if existing:
            return self.update_edge(existing.id, properties=properties)
        
        # Convert edge_type string to GraphEdgeType enum
        try:
            edge_type_enum = GraphEdgeType(edge_type)
        except ValueError:
            edge_type_enum = GraphEdgeType.REFERENCES
        
        edge = GraphEdge(
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            edge_type=edge_type_enum,
            properties=properties or {}
        )
        
        db = get_database_service()
        client = db._get_client()
        
        data = edge.to_dict()
        data["created_at"] = edge.created_at.isoformat()
        data["updated_at"] = edge.updated_at.isoformat()
        
        result = client.table("graph_edges").insert(data).execute()
        if not result.data:
            raise RuntimeError("Failed to create graph edge")
        
        created_edge = GraphEdge.from_dict(result.data[0])
        logger.info(f"Created graph edge: {created_edge.id} ({created_edge.edge_type.value})")
        return created_edge
    
    def get_edge(self, source_node_id: str, target_node_id: str, edge_type: str) -> Optional[GraphEdge]:
        """Get an edge between two nodes of a specific type."""
        if not self.is_available():
            return None
        
        db = get_database_service()
        client = db._get_client()
        
        result = client.table("graph_edges").select("*").eq("source_node_id", source_node_id).eq("target_node_id", target_node_id).eq("edge_type", edge_type).single().execute()
        if not result.data:
            return None
        
        return GraphEdge.from_dict(result.data)
    
    def get_edges_from(self, node_id: str, edge_type: Optional[str] = None) -> List[GraphEdge]:
        """Get all edges originating from a node."""
        if not self.is_available():
            return []
        
        db = get_database_service()
        client = db._get_client()
        
        query = client.table("graph_edges").select("*").eq("source_node_id", node_id)
        if edge_type:
            query = query.eq("edge_type", edge_type)
        
        result = query.execute()
        return [GraphEdge.from_dict(e) for e in (result.data or [])]
    
    def get_edges_to(self, node_id: str, edge_type: Optional[str] = None) -> List[GraphEdge]:
        """Get all edges targeting a node."""
        if not self.is_available():
            return []
        
        db = get_database_service()
        client = db._get_client()
        
        query = client.table("graph_edges").select("*").eq("target_node_id", node_id)
        if edge_type:
            query = query.eq("edge_type", edge_type)
        
        result = query.execute()
        return [GraphEdge.from_dict(e) for e in (result.data or [])]
    
    def get_edge(self, edge_id: str) -> Optional[GraphEdge]:
        """Get an edge by ID."""
        if not self.is_available():
            return None
        
        db = get_database_service()
        client = db._get_client()
        
        result = client.table("graph_edges").select("*").eq("id", edge_id).single().execute()
        if not result.data:
            return None
        
        return GraphEdge.from_dict(result.data)
    
    def update_edge(self, edge_id: str, properties: Dict[str, Any] = None) -> Optional[GraphEdge]:
        """Update an edge."""
        if not self.is_available():
            return None
        
        db = get_database_service()
        client = db._get_client()
        
        current = self.get_edge(edge_id)
        if not current:
            return None
        
        new_properties = current.properties.copy()
        if properties:
            new_properties.update(properties)
        
        current.properties = new_properties
        current.updated_at = datetime.now(timezone.utc)
        
        data = current.to_dict()
        data["updated_at"] = current.updated_at.isoformat()
        data["properties"] = new_properties
        
        result = client.table("graph_edges").update(data).eq("id", edge_id).execute()
        if not result.data:
            return None
        
        return GraphEdge.from_dict(result.data[0])
    
    def delete_edge(self, edge_id: str) -> bool:
        """Delete an edge."""
        if not self.is_available():
            return False
        
        db = get_database_service()
        client = db._get_client()
        
        result = client.table("graph_edges").delete().eq("id", edge_id).execute()
        return bool(result.data)
    
    # ==================== Graph Retrieval & Queries ====================
    
    def get_graph_for_session(self, session_id: str) -> GraphMemory:
        """Get the complete graph memory for a session."""
        if not self.is_available():
            return GraphMemory(session_id=session_id)
        
        # Check cache first
        if session_id in self._session_cache:
            return self._session_cache[session_id]
        
        db = get_database_service()
        client = db._get_client()
        
        # Get nodes for this session
        nodes_result = client.table("graph_nodes").select("*").eq("session_id", session_id).execute()
        nodes = [GraphNode.from_dict(n) for n in (nodes_result.data or [])]
        
        # Get edges for this session (edges where both source and target are in this session)
        node_ids = [n.id for n in nodes]
        if not node_ids:
            return GraphMemory(session_id=session_id)
        
        # Get edges where source or target is in our node set
        edges_result = client.table("graph_edges").select("*").or_(
            f"source_node_id.in.({','.join(node_ids)}),target_node_id.in.({','.join(node_ids)})"
        ).execute()
        edges = [GraphEdge.from_dict(e) for e in (edges_result.data or [])]
        
        # Filter edges to only those where both source and target are in our node set
        node_id_set = set(node_ids)
        edges = [e for e in edges if e.source_node_id in node_id_set and e.target_node_id in node_id_set]
        
        graph = GraphMemory(session_id=session_id)
        graph.nodes = nodes
        graph.edges = edges
        
        # Cache for future requests
        self._session_cache[session_id] = graph
        
        return graph
    
    def invalidate_session_cache(self, session_id: str) -> None:
        """Invalidate cached graph for a session."""
        if session_id in self._session_cache:
            del self._session_cache[session_id]
    
    def get_session_graph_stats(self, session_id: str) -> Dict[str, Any]:
        """Get statistics about a session's graph."""
        if not self.is_available():
            return {"node_count": 0, "edge_count": 0}
        
        db = get_database_service()
        client = db._get_client()
        
        nodes_result = client.table("graph_nodes").select("id", count="exact").eq("session_id", session_id).execute()
        node_count = nodes_result.count or 0
        
        node_ids_result = client.table("graph_nodes").select("id").eq("session_id", session_id).execute()
        node_ids = [n["id"] for n in (node_ids_result.data or [])]
        
        edge_count = 0
        if node_ids:
            edges_result = client.table("graph_edges").select("id", count="exact").or_(
                f"source_node_id.in.({','.join(node_ids)}),target_node_id.in.({','.join(node_ids)})"
            ).execute()
            edge_count = edges_result.count or 0
        
        return {
            "node_count": node_count,
            "edge_count": edge_count,
            "session_id": session_id
        }
    
    # ==================== High-Level Graph Construction ====================
    
    def build_graph_from_session(self, session_id: str) -> GraphMemory:
        """
        Build or rebuild the complete graph for a session from Supabase data.
        This creates nodes and edges for all entities in the session.
        """
        if not self.is_available():
            return GraphMemory(session_id=session_id)
        
        db = get_database_service()
        client = db._get_client()
        
        # Get session
        session = db.get_session(session_id)
        if not session:
            return GraphMemory(session_id=session_id)
        
        # Get image for this session
        image_record = db.get_latest_image_for_session(session_id)
        if not image_record:
            return GraphMemory(session_id=session_id)
        
        # Get analysis results for this session/image
        analyses = db.get_analysis_results_by_session(session_id)
        
        # Build graph
        graph = GraphMemory(session_id=session_id)
        
        # Create session node
        session_node = GraphNode(
            node_type=GraphNodeType.SESSION,
            entity_id=session_id,
            entity_type=EntityType.SESSION,
            properties={"session_name": session.get("session_name", "")},
            session_id=session_id
        )
        self.create_node_from_graph(session_id, session_node)
        graph.add_node(session_node)
        
        # Create image node
        image_node = GraphNode(
            node_type=GraphNodeType.IMAGE,
            entity_id=image_record["id"],
            entity_type=EntityType.IMAGE,
            properties={
                "filename": image_record.get("original_filename", ""),
                "width": image_record.get("width"),
                "height": image_record.get("height"),
                "band_count": image_record.get("band_count"),
                "format": image_record.get("file_type"),
            },
            session_id=session_id
        )
        self.create_node_from_graph(session_id, image_node)
        graph.add_node(image_node)
        
        # Edge: Session contains Image
        self.create_edge(session_node.id, image_node.id, GraphEdgeType.CONTAINS, session_id=session_id)
        graph.add_edge(GraphEdge(
            source_node_id=session_node.id,
            target_node_id=image_node.id,
            edge_type=GraphEdgeType.CONTAINS
        ))
        
        # Create analysis and result nodes
        for analysis in analyses:
            # Analysis node
            analysis_node = GraphNode(
                node_type=GraphNodeType.ANALYSIS,
                entity_id=analysis["id"],
                entity_type=EntityType.ANALYSIS,
                properties={
                    "analysis_type": analysis.get("analysis_type"),
                    "index_type": analysis.get("index_type"),
                    "tool_name": analysis.get("tool_name"),
                    "tool_version": analysis.get("tool_version"),
                    "status": analysis.get("status"),
                    "processing_time_ms": analysis.get("processing_time_ms"),
                },
                session_id=session_id
            )
            self.create_node_from_graph(session_id, analysis_node)
            graph.add_node(analysis_node)
            
# Edge: Image processed by Analysis
            self.create_edge(image_node.id, analysis_node.id, GraphEdgeType.PROCESSED_BY, session_id=session_id)
            graph.add_edge(GraphEdge(
                source_node_id=image_node.id,
                target_node_id=analysis_node.id,
                edge_type=GraphEdgeType.PROCESSED_BY
            ))
            
            # Result node
            if analysis.get("status") == "completed":
                result_node = GraphNode(
                    node_type=GraphNodeType.RESULT,
                    entity_id=analysis["id"],
                    entity_type=EntityType.RESULT,
                    properties={
                        "index_type": analysis.get("index_type"),
                        "statistics": analysis.get("statistics", {}),
                        "status": analysis.get("status"),
                    },
                    session_id=session_id
                )
                self.create_node_from_graph(session_id, result_node)
                graph.add_node(result_node)
                
                # Edge: Analysis generated Result
                self.create_edge(analysis_node.id, result_node.id, GraphEdgeType.GENERATED, session_id=session_id)
                graph.add_edge(GraphEdge(
                    source_node_id=analysis_node.id,
                    target_node_id=result_node.id,
                    edge_type=GraphEdgeType.GENERATED
                ))
                
                # Artifacts
                artifacts = analysis.get("artifacts", [])
                for artifact in artifacts:
                    artifact_node = GraphNode(
                        node_type=GraphEdgeType.ARTIFACT,
                        entity_id=artifact.get("id", str(uuid.uuid4())),
                        entity_type=EntityType.ARTIFACT,
                        properties={
                            "artifact_type": artifact.get("artifact_type"),
                            "format": artifact.get("format"),
                            "description": artifact.get("description"),
                            "storage_path": artifact.get("storage_path"),
                            "size_bytes": artifact.get("size_bytes"),
                            "width": artifact.get("width"),
                            "height": artifact.get("height"),
                        },
                        session_id=session_id
                    )
                    self.create_node_from_graph(session_id, artifact_node)
                    graph.add_node(artifact_node)
                    
                    # Edge: Result generated Artifact
                    self.create_edge(result_node.id, artifact_node.id, GraphEdgeType.GENERATED, session_id=session_id)
                    graph.add_edge(GraphEdge(
                        source_node_id=result_node.id,
                        target_node_id=artifact_node.id,
                        edge_type=GraphEdgeType.GENERATED
                    ))
        
        return graph
    
    def create_node_from_graph(self, session_id: str, node: GraphNode) -> GraphNode:
        """Create a node directly in the graph (bypassing validation for graph building)."""
        if not self.is_available():
            return node
        
        db = get_database_service()
        client = db._get_client()
        
        data = node.to_dict()
        data["created_at"] = node.created_at.isoformat()
        data["updated_at"] = node.updated_at.isoformat()
        
        result = client.table("graph_nodes").insert(data).execute()
        if not result.data:
            raise RuntimeError("Failed to create graph node")
        
        return GraphNode.from_dict(result.data[0])
    
    def create_edge_from_graph(self, session_id: str, source_id: str, target_id: str, edge_type: str, properties: Dict = None) -> GraphEdge:
        """Create an edge directly in the graph (bypassing validation for graph building)."""
        if not self.is_available():
            return GraphEdge(
                source_node_id=source_id,
                target_node_id=target_id,
                edge_type=edge_type,
                properties=properties or {}
            )
        
        edge = GraphEdge(
            source_node_id=source_id,
            target_node_id=target_id,
            edge_type=edge_type,
            properties=properties or {}
        )
        
        db = get_database_service()
        client = db._get_client()
        
        data = edge.to_dict()
        data["created_at"] = edge.created_at.isoformat()
        data["updated_at"] = edge.updated_at.isoformat()
        
        result = client.table("graph_edges").insert(data).execute()
        if not result.data:
            raise RuntimeError("Failed to create graph edge")
        
        return GraphEdge.from_dict(result.data[0])
    
    # ==================== Query & Retrieval ====================
    
    def find_related_analyses(self, session_id: str, image_id: str) -> List[GraphNode]:
        """Find all analyses performed on a specific image."""
        if not self.is_available():
            return []
        
        graph = self.get_graph_for_session(session_id)
        
        # Find image node
        image_node = None
        for node in graph.nodes:
            if node.entity_type == EntityType.IMAGE and node.entity_id == image_id:
                image_node = node
                break
        
        if not image_node:
            return []
        
        # Find analyses that processed this image
        analyses = []
        for edge in graph.get_edges_from(image_node.id):
            if edge.edge_type == GraphEdgeType.PROCESSED_BY:
                target = graph.get_node(edge.target_node_id)
                if target and target.node_type == GraphNodeType.ANALYSIS:
                    analyses.append(target)
        
        return analyses
    
    def get_analysis_history(self, session_id: str, image_id: str) -> List[Dict[str, Any]]:
        """Get complete analysis history for an image in a session."""
        analyses = self.find_related_analyses(session_id, image_id)
        
        history = []
        for analysis in analyses:
            graph = self.get_graph_for_session(session_id)
            
            # Find result for this analysis
            result = None
            for edge in graph.get_edges_from(analysis.id):
                if edge.edge_type == GraphEdgeType.GENERATED:
                    target = graph.get_node(edge.target_node_id)
                    if target and target.node_type == GraphNodeType.RESULT:
                        result = target
                        break
            
            history.append({
                "analysis_id": analysis.id,
                "analysis_type": analysis.properties.get("analysis_type"),
                "index_type": analysis.properties.get("index_type"),
                "status": analysis.properties.get("status"),
                "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
                "result": {
                    "id": result.id if result else None,
                    "index_type": result.properties.get("index_type") if result else None,
                    "statistics": result.properties.get("statistics") if result else None,
                    "band_mapping": result.properties.get("source_band_mapping", []) if result else [],
                } if result else None,
                "artifacts": [
                    {
                        "type": a.properties.get("artifact_type"),
                        "format": a.properties.get("format"),
                        "storage_path": a.properties.get("storage_path"),
                        "description": a.properties.get("description"),
                    }
                    for edge in graph.get_edges_from(result.id) if result
                    for a in [graph.get_node(edge.target_node_id)] if a
                    if a and a.node_type == GraphNodeType.ARTIFACT
                ] if result else []
            })
        
        return history
    
    def find_analyses_by_type(self, session_id: str, analysis_type: str) -> List[GraphNode]:
        """Find all analyses of a specific type in a session."""
        if not self.is_available():
            return []
        
        graph = self.get_graph_for_session(session_id)
        
        results = []
        for node in graph.nodes:
            if node.node_type == GraphNodeType.ANALYSIS and node.properties.get("analysis_type") == analysis_type:
                results.append(node)
        
        return results
    
    def get_result_for_analysis(self, session_id: str, analysis_id: str) -> Optional[GraphNode]:
        """Get the result node for a specific analysis."""
        if not self.is_available():
            return None
        
        graph = self.get_graph_for_session(session_id)
        
        analysis_node = graph.get_node(analysis_id)
        if not analysis_node:
            return None
        
        for edge in graph.get_edges_from(analysis_id):
            if edge.edge_type == GraphEdgeType.GENERATED:
                target = graph.get_node(edge.target_node_id)
                if target and target.node_type == GraphNodeType.RESULT:
                    return target
        
        return None
    
    def get_artifacts_for_result(self, session_id: str, result_id: str) -> List[GraphNode]:
        """Get all artifacts for a result."""
        if not self.is_available():
            return []
        
        graph = self.get_graph_for_session(session_id)
        result_node = graph.get_node(result_id)
        
        if not result_node:
            return []
        
        artifacts = []
        for edge in graph.get_edges_from(result_id):
            if edge.edge_type == GraphEdgeType.GENERATED:
                target = graph.get_node(edge.target_node_id)
                if target and target.node_type == GraphNodeType.ARTIFACT:
                    artifacts.append(target)
        
        return artifacts
    
    # ==================== Conversation Memory ====================
    
    def link_message_to_entities(self, session_id: str, message_id: str, entity_ids: List[str], entity_types: List[str], relationship: str = "references") -> List[GraphEdge]:
        """Link a conversation message to relevant entities."""
        if not self.is_available():
            return []
        
        edges = []
        message_node = self.get_node(message_id)
        if not message_node:
            # Try to find or create message node
            message_node = self._ensure_message_node(session_id, message_id)
        
        edge_type = GraphEdgeType.REFERENCES if relationship == "references" else GraphEdgeType.REFERENCES
        
        for entity_id, entity_type in zip(entity_ids, entity_types):
            target = self.get_node_by_entity(session_id, entity_type, entity_id)
            if target:
                edge = self.create_edge(message_node.id, target.id, edge_type, session_id=session_id)
                edges.append(edge)
        
        return edges
    
    def _ensure_message_node(self, session_id: str, message_id: str) -> GraphNode:
        """Ensure a message node exists in the graph."""
        node = self.get_node(message_id)
        if node:
            return node
        
        # Fetch from database
        if not self.is_available():
            return GraphNode(
                node_type=GraphNodeType.CONVERSATION_MESSAGE,
                entity_id=message_id,
                entity_type=EntityType.MESSAGE,
                session_id=session_id
            )
        
        db = get_database_service()
        client = db._get_client()
        
        result = client.table("conversation_messages").select("*").eq("id", message_id).single().execute()
        if not result.data:
            return GraphNode(
                node_type=GraphNodeType.CONVERSATION_MESSAGE,
                entity_id=message_id,
                entity_type=EntityType.MESSAGE,
                session_id=session_id
            )
        
        msg = result.data
        node = GraphNode(
            node_type=GraphNodeType.CONVERSATION_MESSAGE,
            entity_id=message_id,
            entity_type=EntityType.MESSAGE,
            properties={
                "role": msg.get("role"),
                "content": msg.get("content")[:200],  # Truncate for storage
                "intent_type": msg.get("intent_type"),
            },
            session_id=session_id
        )
        
        return self.create_node(
            session_id=session_id,
            node_type=GraphNodeType.CONVERSATION_MESSAGE,
            entity_id=message_id,
            entity_type=EntityType.MESSAGE,
            properties=node.properties
        )
    
    # ==================== Comparison Operations ====================
    
    def create_comparison(
        self,
        session_id: str,
        result_id_1: str,
        result_id_2: str,
        comparison_data: Dict[str, Any],
        comparison_id: str = None
    ) -> GraphNode:
        """
        Create a comparison node linking two analysis results.
        
        Args:
            session_id: Session ID
            result_id_1: First result entity ID
            result_id_2: Second result entity ID
            comparison_data: Comparison statistics and metadata
            comparison_id: Optional comparison ID
            
        Returns:
            Created comparison GraphNode
        """
        if not self.is_available():
            raise RuntimeError("Graph Memory persistence not configured")
        
        # Create comparison node
        comparison_node = GraphNode(
            node_type=GraphNodeType.COMPARISON,
            entity_id=comparison_id or str(uuid.uuid4()),
            entity_type="analysis_comparisons",  # Virtual entity type
            properties={
                "result_id_1": result_id_1,
                "result_id_2": result_id_2,
                "comparison_type": comparison_data.get("analysis_type", "unknown"),
                "statistics_comparison": comparison_data.get("statistics_comparison", {}),
                "compatibility": comparison_data.get("compatibility", {}),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            session_id=session_id
        )
        
        # Persist comparison node
        created_comparison = self.create_node_from_graph(session_id, comparison_node)
        
        # Get result nodes
        graph = self.get_graph_for_session(session_id)
        result_node_1 = None
        result_node_2 = None
        
        for node in graph.nodes:
            if node.entity_type == EntityType.RESULT and node.entity_id == result_id_1:
                result_node_1 = node
            elif node.entity_type == EntityType.RESULT and node.entity_id == result_id_2:
                result_node_2 = node
        
        # Create edges: Comparison -> Result (COMPARISON_OF)
        if result_node_1:
            self.create_edge_from_graph(
                session_id, created_comparison.id, result_node_1.id, 
                GraphEdgeType.COMPARISON_OF
            )
            # Also create symmetric edge: Result COMPARED_WITH Result
            self.create_edge_from_graph(
                session_id, result_node_1.id, result_node_2.id,
                GraphEdgeType.COMPARED_WITH, 
                properties={"comparison_id": created_comparison.id}
            )
        
        if result_node_2:
            self.create_edge_from_graph(
                session_id, created_comparison.id, result_node_2.id,
                GraphEdgeType.COMPARISON_OF
            )
        
        return created_comparison
    
    def get_comparisons_for_session(self, session_id: str) -> List[GraphNode]:
        """Get all comparison nodes for a session."""
        if not self.is_available():
            return []
        
        graph = self.get_graph_for_session(session_id)
        return [n for n in graph.nodes if n.node_type == GraphNodeType.COMPARISON]
    
    def get_comparison_details(self, session_id: str, comparison_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed comparison information including linked results."""
        if not self.is_available():
            return None
        
        graph = self.get_graph_for_session(session_id)
        comparison_node = graph.get_node(comparison_id)
        
        if not comparison_node or comparison_node.node_type != GraphNodeType.COMPARISON:
            return None
        
        # Get linked results via COMPARISON_OF edges
        results = []
        for edge in graph.get_edges_from(comparison_id):
            if edge.edge_type == GraphEdgeType.COMPARISON_OF:
                target = graph.get_node(edge.target_node_id)
                if target:
                    results.append(target)
        
        return {
            "comparison": comparison_node.to_dict(),
            "results": [r.to_dict() for r in results],
        }
    
    def find_comparisons_for_result(self, session_id: str, result_id: str) -> List[GraphNode]:
        """Find all comparisons involving a specific result."""
        if not self.is_available():
            return []
        
        graph = self.get_graph_for_session(session_id)
        comparisons = []
        
        # Find COMPARED_WITH edges from this result
        for edge in graph.get_edges_from(result_id):
            if edge.edge_type == GraphEdgeType.COMPARED_WITH:
                # Find the comparison node that links them
                for comp_edge in graph.get_edges_to(edge.target_node_id):
                    if comp_edge.edge_type == GraphEdgeType.COMPARISON_OF:
                        comp_node = graph.get_node(comp_edge.source_node_id)
                        if comp_node and comp_node.node_type == GraphNodeType.COMPARISON:
                            comparisons.append(comp_node)
        
        return comparisons


# Singleton instance
_graph_memory_service: Optional[GraphMemoryService] = None


def get_graph_memory_service() -> GraphMemoryService:
    """Get the graph memory service singleton."""
    global _graph_memory_service
    if _graph_memory_service is None:
        _graph_memory_service = GraphMemoryService()
    return _graph_memory_service