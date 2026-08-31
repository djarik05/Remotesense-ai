"""Orchestrator for intent recognition, analysis routing, and context management."""
from typing import Dict, Any, List, Optional, Literal, TYPE_CHECKING
from enum import Enum
from dataclasses import dataclass, field
import json

if TYPE_CHECKING:
    from tools import NDVITool, NDWITool
    from services.session_service import SessionService
    from services.graph_memory_service import GraphMemoryService

from core.spectral_bands import (
    DatasetSpectralProfile, 
    SpectralRole, 
    build_spectral_profile_from_metadata,
    create_analysis_band_mapping
)
from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
from services.mcp_tools import get_mcp_server
from services.mcp_server import MCPToolCategory
from core.nl_intent import (
    StructuredAnalyticalRequest, WorkflowExecutionResult, WorkflowStatus,
    AnalysisPlanner, RequestType, AnalysisCapability
)


def _get_session_service():
    from services.session_service import get_session_service
    return get_session_service()


def _get_graph_memory_service():
    from services.graph_memory_service import get_graph_memory_service
    return get_graph_memory_service()


class IntentType(Enum):
    VEGETATION = "vegetation"
    WATER = "water"
    LANDCOVER = "landcover"
    OBJECT_DETECT = "object_detection"
    CHANGE_DETECT = "change_detection"
    GENERAL_VLM = "general_vlm"
    METADATA = "metadata"
    COMPARISON = "comparison"
    IMAGE_MANAGEMENT = "image_management"


@dataclass
class Intent:
    type: IntentType
    confidence: float
    parameters: Dict[str, Any] = field(default_factory=dict)
    required_roles: List[str] = field(default_factory=list)  # SpectralRole values
    fallback_available: bool = True
    suggested_tool: Optional[str] = None
    target_image_ids: List[str] = field(default_factory=list)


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
        self.session_images: Dict[str, Dict[str, Any]] = {}  # image_id -> {metadata, image_data}
        
        # Phase 6: Analysis Planner for structured analytical requests
        self.analysis_planner = AnalysisPlanner(orchestrator=self)
        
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
            IntentType.COMPARISON: [
                "compare", "comparison", "difference", "change", "versus", "vs",
                "between", "relative", "how does", "compared to"
            ],
            IntentType.IMAGE_MANAGEMENT: [
                "switch", "change image", "other image", "next image", "previous image",
                "list images", "show images", "select image", "active image"
            ],
        }
        
        # Map intent types to required spectral roles
        self.role_requirements = {
            IntentType.VEGETATION: [SpectralRole.RED.value, SpectralRole.NIR.value],
            IntentType.WATER: [SpectralRole.GREEN.value, SpectralRole.NIR.value],
            IntentType.LANDCOVER: [SpectralRole.RED.value, SpectralRole.GREEN.value, SpectralRole.BLUE.value],
            IntentType.OBJECT_DETECT: [SpectralRole.RED.value, SpectralRole.GREEN.value, SpectralRole.BLUE.value],
            IntentType.CHANGE_DETECT: [SpectralRole.RED.value, SpectralRole.GREEN.value, SpectralRole.BLUE.value],
            IntentType.COMPARISON: [],  # Depends on the analysis type being compared
            IntentType.IMAGE_MANAGEMENT: [],
        }
        
        # Map intent types to analysis tools
        self.tool_map = {
            IntentType.VEGETATION: "ndvi",
            IntentType.WATER: "ndwi",
        }
    
    def classify_intent(self, query: str, metadata: Dict[str, Any] = None, 
                       session_images: Dict[str, Dict[str, Any]] = None) -> Intent:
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
        
        # For COMPARISON intent, determine target images and analysis type
        target_image_ids = []
        if best_intent == IntentType.COMPARISON and session_images:
            # Find which analysis type is being compared
            if "ndvi" in query_lower or "vegetation" in query_lower:
                suggested_tool = "ndvi"
                required_roles = [SpectralRole.RED.value, SpectralRole.NIR.value]
            elif "ndwi" in query_lower or "water" in query_lower:
                suggested_tool = "ndwi"
                required_roles = [SpectralRole.GREEN.value, SpectralRole.NIR.value]
            
            # Get all image IDs from session
            target_image_ids = list(session_images.keys())
        
        # For IMAGE_MANAGEMENT, no spectral roles needed
        if best_intent == IntentType.IMAGE_MANAGEMENT:
            required_roles = []
            suggested_tool = None
        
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
            suggested_tool=suggested_tool,
            target_image_ids=target_image_ids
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
        self.session_images = {}
    
    # ==================== Multi-Image Session Management ====================
    
    def add_session_image(self, image_id: str, metadata: Dict[str, Any], image_data: Any = None):
        """Add an image to the session."""
        self.session_images[image_id] = {
            "metadata": metadata,
            "image_data": image_data,
        }
        # If this is the first image, set as active
        if not self.context.current_image_metadata:
            self.context.current_image_metadata = metadata
            self.context.current_image_data = image_data
            self.context.current_image_id = image_id
    
    def get_session_image_ids(self) -> List[str]:
        """Get all image IDs in the session."""
        return list(self.session_images.keys())
    
    def get_session_image_metadata(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific session image."""
        if image_id in self.session_images:
            return self.session_images[image_id]["metadata"]
        return None
    
    def get_session_image_data(self, image_id: str) -> Any:
        """Get image data for a specific session image."""
        if image_id in self.session_images:
            return self.session_images[image_id]["image_data"]
        return None
    
    def set_active_image(self, image_id: str, metadata: Dict[str, Any] = None, image_data: Any = None):
        """Set the active image for analysis."""
        if image_id not in self.session_images:
            if metadata is not None:
                self.add_session_image(image_id, metadata, image_data)
            else:
                raise ValueError(f"Image {image_id} not in session")
        else:
            if metadata is not None:
                self.session_images[image_id]["metadata"] = metadata
            if image_data is not None:
                self.session_images[image_id]["image_data"] = image_data
        
        self.context.current_image_id = image_id
        self.context.current_image_metadata = self.session_images[image_id]["metadata"]
        self.context.current_image_data = self.session_images[image_id]["image_data"]
        self.context.spectral_profile = build_spectral_profile_from_metadata(
            self.context.current_image_metadata
        )
    
    def remove_session_image(self, image_id: str):
        """Remove an image from the session."""
        if image_id in self.session_images:
            del self.session_images[image_id]
        
        # If we removed the active image, switch to another
        if self.context.current_image_id == image_id:
            if self.session_images:
                # Switch to the first available image
                new_id = next(iter(self.session_images))
                self.set_active_image(new_id)
            else:
                self.context.current_image_id = None
                self.context.current_image_metadata = {}
                self.context.current_image_data = None
                self.context.spectral_profile = None
    
    # ==================== Image Compatibility Checking ====================
    
    def check_image_compatibility(self, image_id_1: str, image_id_2: str) -> Dict[str, Any]:
        """
        Check if two images are compatible for comparison.
        
        Returns a dict with:
        - compatible: bool
        - issues: list of compatibility issues
        - warnings: list of warnings (minor issues)
        - common_analyses: list of analysis types both images support
        - image_1: metadata summary of image 1
        - image_2: metadata summary of image 2
        """
        # Get metadata for both images
        meta1 = self.get_session_image_metadata(image_id_1)
        meta2 = self.get_session_image_metadata(image_id_2)
        
        if not meta1:
            return {
                "compatible": False,
                "issues": [f"Image {image_id_1} not found in session"],
                "warnings": [],
                "common_analyses": [],
                "image_1": None,
                "image_2": None
            }
        
        if not meta2:
            return {
                "compatible": False,
                "issues": [f"Image {image_id_2} not found in session"],
                "warnings": [],
                "common_analyses": [],
                "image_1": None,
                "image_2": None
            }
        
        issues = []
        warnings = []
        
        # Check CRS compatibility
        crs1 = meta1.get("crs")
        crs2 = meta2.get("crs")
        if crs1 and crs2 and crs1 != crs2:
            issues.append(f"CRS mismatch: {crs1} vs {crs2}")
        
        # Check dimensions
        width1, height1 = meta1.get("width"), meta1.get("height")
        width2, height2 = meta2.get("width"), meta2.get("height")
        if width1 != width2 or height1 != height2:
            warnings.append(f"Dimension mismatch: {width1}x{height1} vs {width2}x{height2}")
        
        # Check spatial resolution
        res1 = meta1.get("resolution")
        res2 = meta2.get("resolution")
        if res1 and res2 and res1 != res2:
            warnings.append(f"Resolution mismatch: {res1} vs {res2}")
        
        # Check geospatial alignment (bounds)
        bounds1 = meta1.get("bounds")
        bounds2 = meta2.get("bounds")
        if bounds1 and bounds2 and bounds1 != bounds2:
            warnings.append("Geospatial bounds differ - images may not align perfectly")
        
        # Check spectral band compatibility - find common analyses
        profile1 = build_spectral_profile_from_metadata(meta1)
        profile2 = build_spectral_profile_from_metadata(meta2)
        
        # Get available tools from registry
        from tools import get_tool_registry
        registry = get_tool_registry()
        available_tools = registry.list_tools()
        
        common_analyses = []
        for tool_info in available_tools:
            tool_name = tool_info["name"]
            required_roles = tool_info["required_roles"]
            
            can_run_1 = all(profile1.has_role(SpectralRole(r)) for r in required_roles)
            can_run_2 = all(profile2.has_role(SpectralRole(r)) for r in required_roles)
            
            if can_run_1 and can_run_2:
                common_analyses.append(tool_name)
        
        # If no common analyses, it's an issue
        if not common_analyses:
            issues.append("No common analysis types supported by both images")
        
        # Build image summaries
        img1_summary = {
            "id": image_id_1,
            "file_name": meta1.get("file_name"),
            "width": width1,
            "height": height1,
            "band_count": meta1.get("band_count"),
            "crs": crs1,
            "bounds": bounds1,
            "resolution": res1,
        }
        
        img2_summary = {
            "id": image_id_2,
            "file_name": meta2.get("file_name"),
            "width": width2,
            "height": height2,
            "band_count": meta2.get("band_count"),
            "crs": crs2,
            "bounds": bounds2,
            "resolution": res2,
        }
        
        compatible = len(issues) == 0
        
        return {
            "compatible": compatible,
            "issues": issues,
            "warnings": warnings,
            "common_analyses": common_analyses,
            "image_1": img1_summary,
            "image_2": img2_summary,
        }
    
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
        
        # Get the appropriate tool (legacy) - import locally to avoid circular import
        from tools import NDVITool, NDWITool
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

    # ==================== Phase 6: Analysis Planning ====================
    
    def parse_analytical_request(
        self, 
        query: str,
        session_id: str = None,
        user_id: str = None
    ) -> StructuredAnalyticalRequest:
        """
        Parse a natural language query into a StructuredAnalyticalRequest.
        
        This is the Phase 6 entry point that converts natural language into
        a structured request with resolved image references, identified capabilities,
        and execution requirements.
        
        Args:
            query: Natural language query from user
            session_id: Current session ID for context
            user_id: Current user ID for authorization
            
        Returns:
            StructuredAnalyticalRequest with parsed intent and execution plan
        """
        current_image_id = getattr(self.context, 'current_image_id', None)
        
        return self.analysis_planner.parse_natural_language_request(
            query=query,
            session_id=session_id,
            user_id=user_id,
            current_image_id=current_image_id,
            session_images=self.session_images
        )
    
    def create_workflow_from_request(
        self, 
        request: StructuredAnalyticalRequest
    ) -> 'AnalyticalWorkflow':
        """
        Convert a StructuredAnalyticalRequest into an executable AnalyticalWorkflow.
        
        Args:
            request: Parsed analytical request
            
        Returns:
            AnalyticalWorkflow ready for execution by WorkflowExecutor
        """
        return request.to_workflow()
    
    def create_comparison_workflow(
        self,
        image_id_1: str,
        image_id_2: str,
        capability: AnalysisCapability,
        session_id: str = None
    ) -> 'AnalyticalWorkflow':
        """
        Create a specialized comparison workflow for two images.
        
        Args:
            image_id_1: First image ID
            image_id_2: Second image ID
            capability: Analysis capability to compare (e.g., NDVI, NDWI)
            session_id: Session ID for context
            
        Returns:
            AnalyticalWorkflow configured for comparison
        """
        return self.analysis_planner.create_comparison_workflow(
            image_id_1=image_id_1,
            image_id_2=image_id_2,
            capability=capability,
            session_id=session_id
        )


orchestrator = Orchestrator()