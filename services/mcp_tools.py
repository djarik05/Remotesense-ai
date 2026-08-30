"""MCP Tool implementations for RemoteSense AI Phase 3."""
import json
import logging
from typing import Dict, Any, List, Optional, Any as TypingAny
from dataclasses import dataclass, field
from enum import Enum
import json as json_module

# Lazy imports to avoid circular dependencies
def _get_session_service():
    from services import get_session_service
    return get_session_service()

def _get_graph_memory_service():
    from services import get_graph_memory_service
    return get_graph_memory_service()

def _get_analysis_service():
    from services import get_analysis_service
    return get_analysis_service()

def _get_database_service():
    from services import get_database_service
    return get_database_service()

def _get_storage_service():
    from services import get_storage_service
    return get_storage_service()

from core.graph_memory import (
    GraphNodeType, GraphEdgeType, EntityType, GraphNode, GraphEdge, GraphMemory
)
from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from services.mcp_server import MCPTool, MCPToolSchema, MCPToolCategory, MCPToolResult

logger = logging.getLogger(__name__)


class GraphMemoryQueryTool(MCPTool):
    """MCP tool for querying Graph Memory."""
    
    def __init__(self):
        schema = MCPToolSchema(
            name="memory_query",
            description="Query Graph Memory for analytical context, relationships, and historical analyses",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Session ID to query (defaults to current session)"
                    },
                    "query_type": {
                        "type": "string",
                        "enum": [
                            "get_session_graph",
                            "find_analyses_for_image",
                            "get_analysis_history",
                            "get_result_for_analysis",
                            "get_artifacts_for_result",
                            "find_analyses_by_type",
                            "get_session_stats"
                        ],
                        "description": "Type of query to perform"
                    },
                    "image_id": {
                        "type": "string",
                        "description": "Image ID for image-specific queries"
                    },
                    "analysis_id": {
                        "type": "string",
                        "description": "Analysis ID for analysis-specific queries"
                    },
                    "result_id": {
                        "type": "string",
                        "description": "Result ID for result-specific queries"
                    },
                    "analysis_type": {
                        "type": "string",
                        "enum": ["ndvi", "ndwi", "mndwi", "evi", "savi", "vari", "ndbi", "ndsi", "land_cover", "water_detection"],
                        "description": "Analysis type for filtering"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 50, max 200)",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 50
                    }
                },
                "required": ["query_type"]
            },
            requires_auth=True,
            requires_session=True
        )
        super().__init__(schema)
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> TypingAny:
        session_id = input_data.get("session_id") or context.get("session_id")
        query_type = input_data["query_type"]
        limit = min(input_data.get("limit", 50), 200)  # Cap at 200
        
        graph_service = _get_graph_memory_service()
        
        if not graph_service.is_available():
            return {"error": "Graph Memory not available", "session_id": session_id}
        
        if not session_id:
            return {"error": "session_id required", "session_id": session_id}
        
        try:
            if query_type == "get_session_graph":
                graph = graph_service.get_graph_for_session(session_id)
                # Apply limit to nodes, prioritize recent ones
                nodes = graph.nodes[:limit]
                return {
                    "session_id": session_id,
                    "node_count": len(graph.nodes),
                    "edge_count": len(graph.edges),
                    "nodes_returned": len(nodes),
                    "nodes": [n.to_dict() for n in nodes],
                    "edges": [e.to_dict() for e in graph.edges[:limit]]
                }
            
            elif query_type == "find_analyses_for_image":
                image_id = input_data.get("image_id")
                if not image_id:
                    return {"error": "image_id required for find_analyses_for_image"}
                analyses = graph_service.find_related_analyses(session_id, image_id)
                return {
                    "image_id": image_id,
                    "analyses_returned": len(analyses[:limit]),
                    "analyses": [a.to_dict() for a in analyses[:limit]]
                }
            
            elif query_type == "get_analysis_history":
                image_id = input_data.get("image_id")
                if not image_id:
                    return {"error": "image_id required for get_analysis_history"}
                history = graph_service.get_analysis_history(session_id, image_id)
                # Limit the analyses in history
                for key in history:
                    if isinstance(history[key], list):
                        history[key] = history[key][:limit]
                return {"image_id": image_id, "history": history}
            
            elif query_type == "get_result_for_analysis":
                analysis_id = input_data.get("analysis_id")
                if not analysis_id:
                    return {"error": "analysis_id required for get_result_for_analysis"}
                result = graph_service.get_result_for_analysis(session_id, analysis_id)
                return {"analysis_id": analysis_id, "result": result.to_dict() if result else None}
            
            elif query_type == "get_artifacts_for_result":
                result_id = input_data.get("result_id")
                if not result_id:
                    return {"error": "result_id required for get_artifacts_for_result"}
                artifacts = graph_service.get_artifacts_for_result(session_id, result_id)
                return {
                    "result_id": result_id,
                    "artifacts_returned": len(artifacts[:limit]),
                    "artifacts": [a.to_dict() for a in artifacts[:limit]]
                }
            
            elif query_type == "find_analyses_by_type":
                analysis_type = input_data.get("analysis_type")
                if not analysis_type:
                    return {"error": "analysis_type required for find_analyses_by_type"}
                analyses = graph_service.find_analyses_by_type(session_id, analysis_type)
                return {
                    "analysis_type": analysis_type,
                    "analyses_returned": len(analyses[:limit]),
                    "analyses": [a.to_dict() for a in analyses[:limit]]
                }
            
            elif query_type == "get_session_stats":
                stats = graph_service.get_session_graph_stats(session_id)
                return {"session_id": session_id, "stats": stats}
            
            else:
                return {"error": f"Unknown query_type: {query_type}"}
                
        except Exception as e:
            logger.error(f"memory_query failed: {e}")
            return {"error": str(e), "session_id": session_id}


class GraphMemoryWriteTool(MCPTool):
    """MCP tool for writing to Graph Memory (creating nodes/edges)."""
    
    def __init__(self):
        schema = MCPToolSchema(
            name="memory_write",
            description="Create nodes and edges in Graph Memory to record analytical relationships",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Session ID (defaults to current session)"
                    },
                    "operation": {
                        "type": "string",
                        "enum": [
                            "create_node",
                            "create_edge",
                            "update_node",
                            "delete_node",
                            "delete_edge"
                        ],
                        "description": "Write operation to perform"
                    },
                    "node_type": {
                        "type": "string",
                        "enum": [
                            "session", "image", "analysis", "result", "artifact", 
                            "observation", "geographic_reference", "band", "sensor", 
                            "conversation_message"
                        ],
                        "description": "Type of node to create"
                    },
                    "entity_id": {
                        "type": "string",
                        "description": "Entity ID in the primary table (e.g., analysis_results.id, uploaded_images.id)"
                    },
                    "entity_type": {
                        "type": "string",
                        "enum": [
                            "analysis_sessions", "uploaded_images", "analysis_results",
                            "conversation_messages", "analysis_artifacts", "spectral_bands", "sensors"
                        ],
                        "description": "Table name of the referenced entity"
                    },
                    "properties": {
                        "type": "object",
                        "description": "Additional properties for the node"
                    },
                    "source_node_id": {
                        "type": "string",
                        "description": "Source node ID for edge operations"
                    },
                    "target_node_id": {
                        "type": "string",
                        "description": "Target node ID for edge operations"
                    },
                    "edge_type": {
                        "type": "string",
                        "enum": [
                            "contains", "has", "generated", "processed_by", 
                            "generated_by", "explained_by", "references", "belongs_to"
                        ],
                        "description": "Type of edge to create"
                    },
                    "edge_id": {
                        "type": "string",
                        "description": "Edge ID for update/delete operations"
                    },
                    "properties": {
                        "type": "object",
                        "description": "Edge properties"
                    }
                },
                "required": ["operation"]
            },
            requires_auth=True,
            requires_session=True
        )
        super().__init__(schema)
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> TypingAny:
        session_id = input_data.get("session_id") or context.get("session_id")
        operation = input_data["operation"]
        
        graph_service = _get_graph_memory_service()
        
        if not graph_service.is_available():
            return {"error": "Graph Memory not available", "session_id": session_id}
        
        if not session_id:
            return {"error": "session_id required"}
        
        try:
            if operation == "create_node":
                node_type = input_data.get("node_type")
                entity_id = input_data.get("entity_id")
                entity_type = input_data.get("entity_type")
                properties = input_data.get("properties", {})
                
                if not node_type or not entity_id or not entity_type:
                    return {"error": "node_type, entity_id, and entity_type required for create_node"}
                
                node = graph_service.create_node(
                    session_id=session_id,
                    node_type=input_data["node_type"],
                    entity_id=entity_id,
                    entity_type=entity_type,
                    properties=input_data.get("properties", {})
                )
                return {"success": True, "node": node.to_dict()}
            
            elif operation == "create_edge":
                source_id = input_data.get("source_node_id")
                target_id = input_data.get("target_node_id")
                edge_type = input_data.get("edge_type")
                properties = input_data.get("properties", {})
                
                if not source_id or not target_id or not edge_type:
                    return {"error": "source_node_id, target_node_id, and edge_type required for create_edge"}
                
                edge = graph_service.create_edge(
                    source_node_id=source_id,
                    target_node_id=target_id,
                    edge_type=edge_type,
                    properties=properties,
                    session_id=session_id
                )
                return {"success": True, "edge": edge.to_dict()}
            
            elif operation == "update_node":
                node_id = input_data.get("node_id")
                properties = input_data.get("properties", {})
                
                if not node_id:
                    return {"error": "node_id required for update_node"}
                
                node = graph_service.update_node(node_id, properties=properties)
                return {"success": True, "node": node.to_dict() if node else None}
            
            elif operation == "delete_node":
                node_id = input_data.get("node_id")
                if not node_id:
                    return {"error": "node_id required for delete_node"}
                
                success = graph_service.delete_node(node_id)
                return {"success": success}
            
            elif operation == "delete_edge":
                edge_id = input_data.get("edge_id")
                if not edge_id:
                    return {"error": "edge_id required for delete_edge"}
                
                success = graph_service.delete_edge(edge_id)
                return {"success": success}
            
            else:
                return {"error": f"Unknown operation: {operation}"}
                
        except Exception as e:
            logger.error(f"memory_write failed: {e}")
            return {"error": str(e), "session_id": session_id}


class AnalysisRetrieveTool(MCPTool):
    """MCP tool for retrieving analysis results and metadata."""
    
    def __init__(self):
        schema = MCPToolSchema(
            name="analysis_retrieve",
            description="Retrieve scientific analysis results, statistics, and metadata from persisted analyses",
            category=MCPToolCategory.ANALYSIS_RETRIEVAL,
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Session ID (defaults to current session)"
                    },
                    "query_type": {
                        "type": "string",
                        "enum": [
                            "get_latest_analysis",
                            "get_analysis_by_id",
                            "get_analyses_for_session",
                            "get_analyses_for_image",
                            "get_analyses_by_type",
                            "get_failed_analyses"
                        ],
                        "description": "Type of retrieval query"
                    },
                    "image_id": {
                        "type": "string",
                        "description": "Image ID for image-specific queries"
                    },
                    "analysis_id": {
                        "type": "string",
                        "description": "Analysis ID for specific analysis queries"
                    },
                    "analysis_type": {
                        "type": "string",
                        "enum": [
                            "ndvi", "ndwi", "mndwi", "evi", "savi", "vari", 
                            "ndbi", "ndsi", "land_cover", "water_detection"
                        ],
                        "description": "Analysis type for filtering"
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "running", "completed", "failed", "cancelled"],
                        "description": "Filter by analysis status"
                    }
                },
                "required": ["query_type"]
            },
            requires_auth=True,
            requires_session=True
        )
        super().__init__(schema)
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> TypingAny:
        session_id = input_data.get("session_id") or context.get("session_id")
        query_type = input_data["query_type"]
        
        analysis_service = _get_analysis_service()
        
        if not analysis_service.is_available():
            return {"error": "Analysis service not available", "session_id": session_id}
        
        if not session_id:
            return {"error": "session_id required"}
        
        try:
            if query_type == "get_latest_analysis":
                analysis_type = input_data.get("analysis_type")
                result = analysis_service.get_latest_result_for_session(
                    session_id, 
                    AnalysisType(analysis_type) if analysis_type else None
                )
                return {"analysis": result.to_dict() if result else None}
            
            elif query_type == "get_analysis_by_id":
                analysis_id = input_data.get("analysis_id")
                if not analysis_id:
                    return {"error": "analysis_id required for get_analysis_by_id"}
                result = analysis_service.get_analysis_result(analysis_id)
                return {"analysis": result.to_dict() if result else None}
            
            elif query_type == "get_analyses_for_session":
                image_id = input_data.get("image_id")
                status = input_data.get("status")
                analysis_type = input_data.get("analysis_type")
                atype = AnalysisType(analysis_type) if analysis_type else None
                astatus = AnalysisStatus(status) if status else None
                results = analysis_service.get_results_by_session(session_id, atype, astatus)
                if image_id:
                    results = [r for r in results if r.image_id == image_id]
                return {"analyses": [r.to_dict() for r in results]}
            
            elif query_type == "get_analyses_for_image":
                image_id = input_data.get("image_id")
                if not image_id:
                    return {"error": "image_id required for get_analyses_for_image"}
                results = analysis_service.get_results_by_image(image_id)
                return {"analyses": [r.to_dict() for r in results]}
            
            elif query_type == "get_analyses_by_type":
                analysis_type = input_data.get("analysis_type")
                if not analysis_type:
                    return {"error": "analysis_type required for get_analyses_by_type"}
                results = analysis_service.get_results_by_session(
                    session_id, AnalysisType(analysis_type)
                )
                return {"analyses": [r.to_dict() for r in results]}
            
            elif query_type == "get_failed_analyses":
                results = analysis_service.get_results_by_session(
                    session_id, status=AnalysisStatus.FAILED
                )
                return {"analyses": [r.to_dict() for r in results]}
            
            else:
                return {"error": f"Unknown query_type: {query_type}"}
                
        except Exception as e:
            logger.error(f"analysis_retrieve failed: {e}")
            return {"error": str(e), "session_id": session_id}


class SessionManagementTool(MCPTool):
    """MCP tool for session management operations."""
    
    def __init__(self):
        schema = MCPToolSchema(
            name="session_management",
            description="Manage analysis sessions - create, list, switch, and reset sessions",
            category=MCPToolCategory.SESSION_MANAGEMENT,
            input_schema={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "create_session",
                            "list_sessions",
                            "get_session",
                            "reset_session",
                            "delete_session"
                        ],
                        "description": "Session operation to perform"
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Session ID (for operations on specific session)"
                    },
                    "session_name": {
                        "type": "string",
                        "description": "Optional name for new session"
                    }
                },
                "required": ["operation"]
            },
            requires_auth=True,
            requires_session=False
        )
        super().__init__(schema)
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> TypingAny:
        operation = input_data["operation"]
        
        session_service = _get_session_service()
        
        if not session_service.is_available():
            return {"error": "Session service not available"}
        
        try:
            if operation == "create_session":
                session_name = input_data.get("session_name")
                session = session_service.create_session(session_name)
                return {"success": True, "session": session}
            
            elif operation == "list_sessions":
                limit = input_data.get("limit", 20)
                sessions = session_service.list_sessions(limit)
                return {"sessions": sessions}
            
            elif operation == "get_session":
                session_id = input_data.get("session_id")
                if not session_id:
                    return {"error": "session_id required for get_session"}
                session = session_service.get_session(session_id)
                return {"session": session}
            
            elif operation == "reset_session":
                session_id = input_data.get("session_id")
                if not session_id:
                    return {"error": "session_id required for reset_session"}
                success = session_service.reset_session(session_id)
                return {"success": success}
            
            elif operation == "delete_session":
                session_id = input_data.get("session_id")
                if not session_id:
                    return {"error": "session_id required for delete_session"}
                success = session_service.delete_session(session_id)
                return {"success": success}
            
            else:
                return {"error": f"Unknown operation: {operation}"}
                
        except Exception as e:
            logger.error(f"session_management failed: {e}")
            return {"error": str(e)}


class ImageInspectionTool(MCPTool):
    """MCP tool for inspecting image metadata and capabilities."""
    
    def __init__(self):
        schema = MCPToolSchema(
            name="image_inspection",
            description="Inspect image metadata, spectral capabilities, and analysis capabilities",
            category=MCPToolCategory.IMAGE_INSPECTION,
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Session ID (defaults to current session)"
                    },
                    "image_id": {
                        "type": "string",
                        "description": "Specific image ID to inspect (defaults to current image)"
                    },
                    "query_type": {
                        "type": "string",
                        "enum": [
                            "get_metadata",
                            "get_spectral_profile",
                            "check_ndvi_capability",
                            "check_ndwi_capability",
                            "check_mndwi_capability",
                            "list_available_analyses"
                        ],
                        "description": "Type of inspection to perform"
                    }
                },
                "required": ["query_type"]
            },
            requires_auth=True,
            requires_session=True
        )
        super().__init__(schema)
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> TypingAny:
        session_id = input_data.get("session_id") or context.get("session_id")
        query_type = input_data["query_type"]
        image_id = input_data.get("image_id")
        
        session_service = _get_session_service()
        
        if not session_service.is_available():
            return {"error": "Session service not available"}
        
        if not session_id:
            return {"error": "session_id required"}
        
        # Get image record
        if image_id:
            image_record = session_service.get_image(image_id)
        else:
            image_record = session_service.get_session_image(session_id)
        
        if not image_record:
            return {"error": "No image found", "session_id": session_id}
        
        try:
            if query_type == "get_metadata":
                return {"image": image_record}
            
            elif query_type == "get_spectral_profile":
                graph_service = _get_graph_memory_service()
                if not graph_service.is_available():
                    return {"error": "Graph Memory not available"}
                
                # Get image metadata
                metadata = image_record
                from core.spectral_bands import build_spectral_profile_from_metadata
                profile = build_spectral_profile_from_metadata(metadata)
                
                return {
                    "image_id": image_record["id"],
                    "band_count": profile.band_count,
                    "sensor": profile.sensor_name,
                    "platform": profile.platform,
                    "bands": [b.to_dict() for b in profile.bands]
                }
            
            elif query_type == "check_ndvi_capability":
                from core.spectral_bands import build_spectral_profile_from_metadata, SpectralRole
                
                metadata = image_record
                profile = build_spectral_profile_from_metadata(metadata)
                
                can_compute = profile.can_compute_ndvi()
                missing = profile.get_missing_roles([SpectralRole.RED, SpectralRole.NIR])
                
                return {
                    "can_compute": can_compute,
                    "missing_bands": [m.value for m in missing],
                    "available_bands": [f"{b.name}({b.spectral_role.value})" for b in profile.bands if b.spectral_role != SpectralRole.UNKNOWN]
                }
            
            elif query_type == "check_ndwi_capability":
                from core.spectral_bands import build_spectral_profile_from_metadata, SpectralRole
                metadata = image_record
                profile = build_spectral_profile_from_metadata(metadata)
                
                can_compute = profile.can_compute_ndwi()
                can_mndwi = profile.can_compute_mndwi()
                missing_ndwi = [m.value for m in profile.get_missing_roles([SpectralRole.GREEN, SpectralRole.NIR])]
                missing_mndwi = [m.value for m in profile.get_missing_roles([SpectralRole.GREEN, SpectralRole.SWIR1])]
                
                return {
                    "can_compute_ndwi": can_compute,
                    "can_compute_mndwi": can_mndwi,
                    "missing_for_ndwi": missing_ndwi,
                    "missing_for_mndwi": missing_mndwi
                }
            
            elif query_type == "check_mndwi_capability":
                return {"error": "Use check_ndwi_capability which includes MNDWI check"}
            
            elif query_type == "list_available_analyses":
                graph_service = _get_graph_memory_service()
                if not graph_service.is_available():
                    return {"error": "Graph Memory not available"}
                
                metadata = image_record
                from core.spectral_bands import build_spectral_profile_from_metadata, SpectralRole
                profile = build_spectral_profile_from_metadata(metadata)
                
                available = []
                if profile.can_compute_ndvi():
                    available.append({"type": "ndvi", "name": "NDVI", "requires": ["red", "nir"]})
                if profile.can_compute_ndwi():
                    available.append({"type": "ndwi", "name": "NDWI", "requires": ["green", "nir"]})
                if profile.can_compute_mndwi():
                    available.append({"type": "mndwi", "name": "MNDWI", "requires": ["green", "swir1"]})
                
                return {"available_analyses": available, "band_count": profile.band_count}
            
            else:
                return {"error": f"Unknown query_type: {query_type}"}
                
        except Exception as e:
            logger.error(f"image_inspection failed: {e}")
            return {"error": str(e)}


# ============ MCP Tool Registry ============

# List of all available MCP tools
MCP_TOOLS = [
    GraphMemoryQueryTool,
    GraphMemoryWriteTool,
    AnalysisRetrieveTool,
    SessionManagementTool,
    ImageInspectionTool,
]


def register_all_tools(server: 'MCPServer') -> None:
    """Register all MCP tools with the server."""
    for tool_class in MCP_TOOLS:
        tool = tool_class()
        server.register_tool(tool)
        logger.info(f"Registered MCP tool: {tool.schema.name}")


class ComparisonCreateTool(MCPTool):
    """MCP tool for creating comparison records in Graph Memory."""
    
    def __init__(self):
        schema = MCPToolSchema(
            name="comparison_create",
            description="Create a comparison between two analysis results and persist to Graph Memory",
            category=MCPToolCategory.GRAPH_MEMORY,
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Session ID (defaults to current session)"
                    },
                    "result_id_1": {
                        "type": "string",
                        "description": "First analysis result ID"
                    },
                    "result_id_2": {
                        "type": "string",
                        "description": "Second analysis result ID"
                    },
                    "comparison_data": {
                        "type": "object",
                        "description": "Comparison statistics and metadata from compare_analysis_results",
                        "properties": {
                            "analysis_type": {"type": "string"},
                            "statistics_comparison": {"type": "object"},
                            "compatibility": {"type": "object"},
                            "band_mapping": {"type": "object"}
                        },
                        "required": ["analysis_type", "statistics_comparison"]
                    }
                },
                "required": ["result_id_1", "result_id_2", "comparison_data"]
            },
            requires_auth=True,
            requires_session=True
        )
        super().__init__(schema)
    
    def _execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> TypingAny:
        session_id = input_data.get("session_id") or context.get("session_id")
        result_id_1 = input_data.get("result_id_1")
        result_id_2 = input_data.get("result_id_2")
        comparison_data = input_data.get("comparison_data")
        
        graph_service = _get_graph_memory_service()
        
        if not graph_service.is_available():
            return {"error": "Graph Memory not available", "session_id": session_id}
        
        if not session_id:
            return {"error": "session_id required"}
        
        if not result_id_1 or not result_id_2:
            return {"error": "result_id_1 and result_id_2 required"}
        
        if not comparison_data:
            return {"error": "comparison_data required"}
        
        try:
            comparison_node = graph_service.create_comparison(
                session_id=session_id,
                result_id_1=result_id_1,
                result_id_2=result_id_2,
                comparison_data=comparison_data
            )
            return {"success": True, "comparison": comparison_node.to_dict()}
        except Exception as e:
            logger.error(f"comparison_create failed: {e}")
            return {"error": str(e), "session_id": session_id}


# Add to the registry list
MCP_TOOLS.append(ComparisonCreateTool)


def get_mcp_server() -> 'MCPServer':
    """Get the MCP server singleton with all tools registered."""
    from services.mcp_server import get_mcp_server
    server = get_mcp_server()
    
    # Only register tools once
    if not server.tools:
        register_all_tools(server)
    
    return server