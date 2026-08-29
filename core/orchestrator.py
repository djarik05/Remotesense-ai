"""Orchestrator for intent recognition, analysis routing, and context management."""
from typing import Dict, Any, List, Optional, Literal
from enum import Enum
from dataclasses import dataclass, field
import json

from tools import NDVITool, NDWITool
from core.spectral_bands import (
    DatasetSpectralProfile, 
    SpectralRole, 
    build_spectral_profile_from_metadata,
    create_analysis_band_mapping
)
from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from services.mcp_tools import get_mcp_server
from services.mcp_server import MCPToolCategory


class IntentType(Enum):
    VEGETATION = "vegetation"
    WATER = "water"
    LANDCOVER = "landcover"
    OBJECT_DETECT = "object_detection"
    CHANGE_DETECT = "change_detection"
    GENERAL_VLM = "general_vlm"
    METADATA = "metadata"


@dataclass
class Intent:
    type: IntentType
    confidence: float
    parameters: Dict[str, Any] = field(default_factory=dict)
    required_roles: List[str] = field(default_factory=list)  # SpectralRole values
    fallback_available: bool = True
    suggested_tool: Optional[str] = None


@dataclass
class AnalysisContext:
    current_image_metadata: Dict[str, Any] = field(default_factory=dict)
    current_image_data: Any = None
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    last_analysis_result: Optional[AnalysisResult] = None
    spectral_profile: Optional[DatasetSpectralProfile] = None


class Orchestrator:
    """Orchestrates intent recognition, analysis tool execution, and VLM interaction."""
    
    def __init__(self):
        self.context = AnalysisContext()
        self.intent_keywords = {
            IntentType.VEGETATION: [
                "vegetation", "plant", "green", "ndvi", "vari", "evi", "vegetation index",
                "forest", "crop", "agriculture", "greenery", "foliage", "chlorophyll"
            ],
            IntentType.WATER: [
                "water", "river", "lake", "ocean", "sea", "pond", "wetland", "flood",
                "water body", "ndwi", "mndwi", "moisture", "hydrology"
            ],
            IntentType.LANDCOVER: [
                "land cover", "landcover", "land use", "landuse", "classification",
                "terrain", "surface", "cover type", "land type"
            ],
            IntentType.OBJECT_DETECT: [
                "object", "detect", "building", "road", "vehicle", "ship", "aircraft",
                "structure", "infrastructure", "feature"
            ],
            IntentType.CHANGE_DETECT: [
                "change", "difference", "compare", "temporal", "time series",
                "before after", "change detection", "difference map"
            ],
            IntentType.METADATA: [
                "metadata", "information", "properties", "details", "specs",
                "resolution", "crs", "coordinate", "band", "acquisition"
            ],
        }
        
        # Map intent types to required spectral roles
        self.role_requirements = {
            IntentType.VEGETATION: [SpectralRole.RED.value, SpectralRole.NIR.value],
            IntentType.WATER: [SpectralRole.GREEN.value, SpectralRole.NIR.value],
            IntentType.LANDCOVER: [SpectralRole.RED.value, SpectralRole.GREEN.value, SpectralRole.BLUE.value],
            IntentType.OBJECT_DETECT: [SpectralRole.RED.value, SpectralRole.GREEN.value, SpectralRole.BLUE.value],
            IntentType.CHANGE_DETECT: [SpectralRole.RED.value, SpectralRole.GREEN.value, SpectralRole.BLUE.value],
        }
        
        # Map intent types to analysis tools
        self.tool_map = {
            IntentType.VEGETATION: "ndvi",
            IntentType.WATER: "ndwi",
        }
    
    def classify_intent(self, query: str, metadata: Dict[str, Any] = None) -> Intent:
        """Classify user query into intent type with spectral role requirements."""
        query_lower = query.lower()
        scores = {}
        
        for intent_type, keywords in self.intent_keywords.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            if score > 0:
                scores[intent_type] = score
        
        if not scores:
            return Intent(
                type=IntentType.GENERAL_VLM,
                confidence=0.5,
                fallback_available=True
            )
        
        best_intent = max(scores, key=scores.get)
        confidence = min(scores[best_intent] / 3.0, 1.0)
        
        required_roles = self.role_requirements.get(best_intent, [])
        suggested_tool = self.tool_map.get(best_intent)
        
        # Check spectral availability if metadata provided
        fallback_available = True
        if metadata and required_roles:
            spectral_profile = build_spectral_profile_from_metadata(metadata)
            band_check = create_analysis_band_mapping(spectral_profile, 
                                                      [SpectralRole(r) for r in required_roles])
            fallback_available = not band_check["can_proceed"]
        
        return Intent(
            type=best_intent,
            confidence=confidence,
            required_roles=required_roles,
            fallback_available=fallback_available,
            suggested_tool=suggested_tool
        )
    
    def check_spectral_availability(self, intent: Intent, metadata: Dict[str, Any]) -> bool:
        """Check if required spectral bands are available for intent."""
        if not metadata or not intent.required_roles:
            return False
        
        spectral_profile = build_spectral_profile_from_metadata(metadata)
        band_check = create_analysis_band_mapping(spectral_profile, 
                                                  [SpectralRole(r) for r in intent.required_roles])
        return band_check["can_proceed"]
    
    def get_spectral_profile(self, metadata: Dict[str, Any]) -> DatasetSpectralProfile:
        """Build or retrieve spectral profile from metadata."""
        if (self.context.spectral_profile is None or 
            self.context.current_image_metadata != metadata):
            self.context.spectral_profile = build_spectral_profile_from_metadata(metadata)
        return self.context.spectral_profile
    
    def update_context(self, metadata: Dict[str, Any] = None, image_data: Any = None, 
                       user_message: str = None, assistant_response: str = None,
                       analysis_result: AnalysisResult = None):
        """Update analysis context."""
        if metadata:
            self.context.current_image_metadata = metadata
            self.context.spectral_profile = build_spectral_profile_from_metadata(metadata)
        if image_data is not None:
            self.context.current_image_data = image_data
        if user_message:
            self.context.conversation_history.append({"role": "user", "content": user_message})
        if assistant_response:
            self.context.conversation_history.append({"role": "assistant", "content": assistant_response})
        if analysis_result:
            self.context.last_analysis_result = analysis_result
    
    def reset_context(self):
        """Reset analysis context for new image."""
        self.context = AnalysisContext()
    
    def get_context_summary(self) -> str:
        """Get a summary of current context for VLM."""
        meta = self.context.current_image_metadata
        if not meta:
            return "No image loaded."
        
        summary = f"Current image: {meta.get('file_name', 'Unknown')} "
        summary += f"({meta.get('width', 0)}x{meta.get('height', 0)} pixels, "
        summary += f"{meta.get('band_count', 0)} bands). "
        summary += f"Format: {meta.get('format', 'Unknown')}. "
        
        if meta.get("is_georeferenced"):
            summary += f"CRS: {meta.get('crs', 'Unknown')}. "
        
        # Include spectral profile info
        if self.context.spectral_profile:
            profile = self.context.spectral_profile
            bands_with_roles = [
                f"{b.name}({b.spectral_role.value}, conf={b.role_confidence:.1f})" 
                for b in profile.bands if b.spectral_role != SpectralRole.UNKNOWN
            ]
            if bands_with_roles:
                summary += f"Identified bands: {', '.join(bands_with_roles)}. "
            else:
                summary += f"Available bands: {profile.band_count} bands (roles unknown). "
        
        return summary
    
    def should_use_tool(self, intent: Intent, metadata: Dict[str, Any]) -> bool:
        """Determine if deterministic tool should be used (Phase 2+)."""
        if intent.type in (IntentType.VEGETATION, IntentType.WATER):
            return self.check_spectral_availability(intent, metadata)
        return False
    
    def get_tool_message(self, intent: Intent, metadata: Dict[str, Any]) -> str:
        """Get message explaining tool availability with spectral detail."""
        if not metadata:
            return "No image metadata available."
        
        spectral_profile = build_spectral_profile_from_metadata(metadata)
        required = intent.required_roles
        
        band_check = create_analysis_band_mapping(spectral_profile, 
                                                  [SpectralRole(r) for r in required])
        
        if band_check["can_proceed"]:
            mapping_info = []
            for role, info in band_check["mapping"].items():
                mapping_info.append(f"{role}: Band {info['band_index']+1} ({info['band_name']})")
            return (f"Running {intent.type.value} analysis with identified bands: "
                    f"{', '.join(mapping_info)}.")
        
        missing = band_check["missing_bands"]
        available_bands = [f"{b.name}({b.spectral_role.value})" for b in spectral_profile.bands]
        
        if intent.type == IntentType.VEGETATION:
            return ("True NDVI requires Red and Near-Infrared (NIR) spectral bands. "
                    f"The current image contains: {', '.join(available_bands) if available_bands else 'unknown bands'}. "
                    f"Missing: {', '.join(missing)}. Cannot compute NDVI without appropriate multispectral data.")
        
        if intent.type == IntentType.WATER:
            return ("NDWI requires Green and NIR/SWIR spectral bands. "
                    f"Available: {', '.join(available_bands) if available_bands else 'unknown bands'}. "
                    f"Missing: {', '.join(missing)}. Cannot compute NDWI without appropriate multispectral data.")
        
        return f"Required spectral roles {missing} not available. This analysis cannot be performed with the current imagery."
    
    def execute_analysis_tool(self, intent: Intent, image_data: Any, metadata: Dict[str, Any],
                              session_id: str = None, image_id: str = None) -> Dict[str, Any]:
        """
        Execute the appropriate analysis tool based on intent.
        Returns the tool result or an error message.
        Note: This is the legacy interface. Use SessionService.execute_and_persist_analysis 
        for full provenance tracking.
        """
        tool_name = self.tool_map.get(intent.type)
        if not tool_name:
            return {
                "success": False,
                "error": f"No analysis tool available for intent: {intent.type.value}"
            }
        
        # Get the appropriate tool (legacy)
        if tool_name == "ndvi":
            tool = NDVITool()
        elif tool_name == "ndwi":
            tool = NDWITool()
        else:
            return {
                "success": False,
                "error": f"Unknown tool: {tool_name}"
            }
        
        # Validate input using legacy method
        if not tool.validate_input(image_data, metadata):
            return {
                "success": False,
                "error": tool.get_fallback_message(metadata),
                "tool": tool_name
            }
        
        # Execute the tool
        try:
            result = tool.execute(image_data, metadata)
            result["tool"] = tool_name
            result["success"] = True
            return result
        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis failed: {str(e)}",
                "tool": tool_name
            }
    
    def get_analysis_result_for_vlm(self, analysis_result: AnalysisResult) -> str:
        """
        Format analysis result for VLM consumption.
        Returns a structured text summary that the VLM can explain.
        """
        if not analysis_result.is_successful():
            return f"Analysis failed: {analysis_result.error_message or 'Unknown error'}"
        
        return analysis_result.get_summary_for_vlm()

    # ==================== MCP Tool Integration ====================
    
    def _get_mcp_context(self, session_id: str = None, user_id: str = None) -> Dict[str, Any]:
        """Get MCP execution context with session and user info."""
        return {
            "session_id": session_id,
            "user_id": user_id
        }
    
    def query_graph_memory(self, session_id: str, user_id: str, query_type: str, 
                           image_id: str = None, analysis_id: str = None, 
                           result_id: str = None, analysis_type: str = None) -> Dict[str, Any]:
        """
        Query Graph Memory for analytical context and historical analyses.
        
        Args:
            session_id: Session to query
            user_id: User making the request (for authorization)
            query_type: Type of query (get_session_graph, find_analyses_for_image, etc.)
            image_id: Image ID for image-specific queries
            analysis_id: Analysis ID for analysis-specific queries
            result_id: Result ID for result-specific queries
            analysis_type: Analysis type for filtering
            
        Returns:
            Query result or error
        """
        server = get_mcp_server()
        context = self._get_mcp_context(session_id, user_id)
        
        input_data = {
            "query_type": query_type,
            "session_id": session_id
        }
        if image_id:
            input_data["image_id"] = image_id
        if analysis_id:
            input_data["analysis_id"] = analysis_id
        if result_id:
            input_data["result_id"] = result_id
        if analysis_type:
            input_data["analysis_type"] = analysis_type
        
        result = server.execute_tool("memory_query", input_data, context)
        
        if not result.success:
            return {"error": result.error}
        return result.data
    
    def retrieve_analysis(self, session_id: str, user_id: str, query_type: str,
                          image_id: str = None, analysis_id: str = None,
                          analysis_type: str = None, status: str = None) -> Dict[str, Any]:
        """
        Retrieve scientific analysis results from persisted storage.
        
        Args:
            session_id: Session to query
            user_id: User making the request (for authorization)
            query_type: Type of retrieval (get_latest_analysis, get_analysis_by_id, etc.)
            image_id: Image ID for image-specific queries
            analysis_id: Analysis ID for specific analysis
            analysis_type: Analysis type for filtering
            status: Filter by analysis status
            
        Returns:
            Analysis results or error
        """
        server = get_mcp_server()
        context = self._get_mcp_context(session_id, user_id)
        
        input_data = {
            "query_type": query_type,
            "session_id": session_id
        }
        if image_id:
            input_data["image_id"] = image_id
        if analysis_id:
            input_data["analysis_id"] = analysis_id
        if analysis_type:
            input_data["analysis_type"] = analysis_type
        if status:
            input_data["status"] = status
        
        result = server.execute_tool("analysis_retrieve", input_data, context)
        
        if not result.success:
            return {"error": result.error}
        return result.data
    
    def inspect_image(self, session_id: str, user_id: str, query_type: str,
                      image_id: str = None) -> Dict[str, Any]:
        """
        Inspect image metadata and analysis capabilities.
        
        Args:
            session_id: Session containing the image
            user_id: User making the request (for authorization)
            query_type: Type of inspection (get_metadata, get_spectral_profile, etc.)
            image_id: Specific image ID (defaults to current session image)
            
        Returns:
            Inspection results or error
        """
        server = get_mcp_server()
        context = self._get_mcp_context(session_id, user_id)
        
        input_data = {
            "query_type": query_type,
            "session_id": session_id
        }
        if image_id:
            input_data["image_id"] = image_id
        
        result = server.execute_tool("image_inspection", input_data, context)
        
        if not result.success:
            return {"error": result.error}
        return result.data
    
    def manage_session(self, user_id: str, operation: str, 
                       session_id: str = None, session_name: str = None) -> Dict[str, Any]:
        """
        Manage analysis sessions.
        
        Args:
            user_id: User making the request (for authorization)
            operation: Session operation (create_session, list_sessions, etc.)
            session_id: Session ID for operations on specific session
            session_name: Optional name for new session
            
        Returns:
            Operation result or error
        """
        server = get_mcp_server()
        context = self._get_mcp_context(user_id=user_id)
        
        input_data = {"operation": operation}
        if session_id:
            input_data["session_id"] = session_id
        if session_name:
            input_data["session_name"] = session_name
        
        result = server.execute_tool("session_management", input_data, context)
        
        if not result.success:
            return {"error": result.error}
        return result.data
    
    def should_query_memory(self, intent: Intent, query: str) -> bool:
        """
        Determine if Graph Memory retrieval is needed based on intent and query.
        
        Args:
            intent: Classified intent
            query: User query
            
        Returns:
            True if memory query is needed
        """
        # Check for historical/retrieval queries
        memory_keywords = [
            "previous", "past", "history", "earlier", "before", "last time",
            "what was", "show me", "retrieve", "recall", "remember"
        ]
        
        query_lower = query.lower()
        has_memory_keyword = any(kw in query_lower for kw in memory_keywords)
        
        # If asking about previous analyses or results, query memory
        if intent.type in (IntentType.VEGETATION, IntentType.WATER, IntentType.METADATA):
            if has_memory_keyword:
                return True
        
        # Explicit requests for history/stats
        if any(kw in query_lower for kw in ["history", "stats", "statistics", "summary"]):
            return True
        
        return False
    
    def route_request(self, query: str, metadata: Dict[str, Any] = None,
                      session_id: str = None, user_id: str = None) -> Dict[str, Any]:
        """
        Route a user request to the appropriate handler (tool, memory, or VLM).
        
        This is the main entry point that determines:
        1. If scientific analysis is needed (deterministic tool)
        2. If Graph Memory retrieval is needed
        3. If normal VLM response is sufficient
        
        Args:
            query: User query
            metadata: Current image metadata
            session_id: Current session ID
            user_id: Current user ID
            
        Returns:
            Dict with routing decision and any pre-fetched data
        """
        intent = self.classify_intent(query, metadata)
        
        # Check if this is a memory retrieval request
        needs_memory = self.should_query_memory(intent, query)
        
        # Check if this is a scientific analysis request
        needs_analysis = self.should_use_tool(intent, metadata) if metadata else False
        
        result = {
            "intent": intent,
            "needs_analysis": needs_analysis,
            "needs_memory": needs_memory,
            "memory_data": None,
            "analysis_result": None,
            "tool_message": None
        }
        
        # If memory query needed, fetch relevant context
        if needs_memory and session_id and user_id:
            # Determine what to query based on intent
            if intent.type == IntentType.VEGETATION:
                memory_data = self.query_graph_memory(
                    session_id, user_id, "find_analyses_by_type",
                    analysis_type="ndvi"
                )
            elif intent.type == IntentType.WATER:
                memory_data = self.query_graph_memory(
                    session_id, user_id, "find_analyses_by_type",
                    analysis_type="ndwi"
                )
            elif intent.type == IntentType.METADATA:
                memory_data = self.query_graph_memory(
                    session_id, user_id, "get_session_stats"
                )
            else:
                memory_data = self.query_graph_memory(
                    session_id, user_id, "get_session_graph"
                )
            
            result["memory_data"] = memory_data
        
        # If analysis needed and we have session/user, prepare for execution
        if needs_analysis and session_id and user_id:
            # Check if we have a recent result we can reuse
            latest = self.retrieve_analysis(
                session_id, user_id, "get_latest_analysis",
                analysis_type=intent.suggested_tool
            )
            if latest.get("analysis") and latest["analysis"].get("status") == "completed":
                result["analysis_result"] = latest["analysis"]
                result["needs_analysis"] = False  # Reuse existing result
        
        # Get tool message if analysis is needed but bands not available
        if needs_analysis and metadata:
            result["tool_message"] = self.get_tool_message(intent, metadata)
        
        return result


orchestrator = Orchestrator()