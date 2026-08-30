"""Abstract base class for all analysis tools."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List, ClassVar
import numpy as np
from core.spectral_bands import DatasetSpectralProfile, SpectralRole, create_analysis_band_mapping
from core.analysis_result import BandMapping, AnalysisParameters, AnalysisStatistics, AnalysisType


class AnalysisCapability:
    """Describes a scientific analysis capability with its requirements and behavior."""
    
    def __init__(
        self,
        analysis_type: AnalysisType,
        index_name: str,
        formula: str,
        required_roles: List[SpectralRole],
        description: str,
        limitations: List[str],
        output_range: Tuple[float, float],
        default_visualization_colormap: int = None,
        classification_thresholds: Dict[str, Tuple[float, float]] = None,
    ):
        self.analysis_type = analysis_type
        self.index_name = index_name
        self.formula = formula
        self.required_roles = required_roles
        self.description = description
        self.limitations = limitations
        self.output_range = output_range
        self.default_visualization_colormap = default_visualization_colormap
        self.classification_thresholds = classification_thresholds or {}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis_type": self.analysis_type.value,
            "index_name": self.index_name,
            "formula": self.formula,
            "required_roles": [r.value for r in self.required_roles],
            "description": self.description,
            "limitations": self.limitations,
            "output_range": self.output_range,
            "classification_thresholds": self.classification_thresholds,
        }


class BaseAnalysisTool(ABC):
    """Abstract base class for scientific analysis tools with provenance tracking."""
    
    # Class-level capability definition - must be overridden by subclasses
    CAPABILITY: ClassVar[AnalysisCapability] = None
    
    def __init__(self):
        if self.CAPABILITY is None:
            raise NotImplementedError("Subclass must define CAPABILITY class attribute")
        self.name = self.CAPABILITY.analysis_type.value
        self.analysis_type = self.CAPABILITY.analysis_type
        self.required_roles = [r.value for r in self.CAPABILITY.required_roles]
        self.version = "1.0.0"
    
    @abstractmethod
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int], 
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute the core computation.
        
        Args:
            image_data: Full image array (H, W, C)
            band_mapping: Dict mapping role -> band_index (0-based)
            parameters: Analysis parameters
            spectral_profile: Full spectral profile for additional context
            
        Returns:
            Tuple of (result_array, statistics)
        """
        pass
    
    @abstractmethod
    def get_output_raster_key(self) -> str:
        """Return the key for the output raster in the result dict (e.g., 'ndvi_data')."""
        pass
    
    @abstractmethod
    def get_visualization_key(self) -> str:
        """Return the key for the visualization in the result dict (e.g., 'ndvi_visualization')."""
        pass
    
    def get_visualization_colormap(self) -> int:
        """Get the default colormap for visualization."""
        if self.CAPABILITY.default_visualization_colormap:
            return self.CAPABILITY.default_visualization_colormap
        try:
            import cv2
            return cv2.COLORMAP_RdYlGn
        except AttributeError:
            return cv2.COLORMAP_JET
    
    def create_visualization(self, result_array: np.ndarray) -> np.ndarray:
        """Create RGB visualization from result array. Returns uint8 RGB array."""
        import cv2
        from visualization import normalize_for_display
        
        vmin, vmax = self.CAPABILITY.output_range
        normalized = np.clip((result_array - vmin) / (vmax - vmin + 1e-8), 0, 1)
        normalized = (normalized * 255).astype(np.uint8)
        
        colormap = self.get_visualization_colormap()
        try:
            colored = cv2.applyColorMap(normalized, colormap)
        except AttributeError:
            colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    
    def get_required_roles(self) -> list:
        """Get list of required spectral roles."""
        return self.required_roles
    
    def validate_bands(self, spectral_profile: DatasetSpectralProfile, 
                       min_confidence: float = 0.5) -> Dict[str, Any]:
        """
        Validate that required bands are available in the spectral profile.
        
        Returns:
            Dict with 'can_proceed', 'mapping', 'missing_bands', 'band_mapping'
        """
        role_enums = [SpectralRole(r) for r in self.required_roles]
        result = create_analysis_band_mapping(spectral_profile, role_enums, min_confidence)
        
        # Convert to band_index mapping for computation
        band_mapping = {}
        for role_name, info in result["mapping"].items():
            band_mapping[role_name] = info["band_index"]
        
        return {
            "can_proceed": result["can_proceed"],
            "mapping": band_mapping,
            "missing_bands": result["missing_bands"],
            "band_mapping_info": result["mapping"],
        }
    
    def get_capability_info(self) -> Dict[str, Any]:
        """Get full capability information for this tool."""
        return self.CAPABILITY.to_dict()
    
    def execute(self, image_data: np.ndarray, metadata: Dict[str, Any],
                spectral_profile: DatasetSpectralProfile,
                parameters: AnalysisParameters = None,
                min_band_confidence: float = 0.5) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute the full analysis with validation and provenance.
        
        Returns:
            Tuple of (result_dict, computed_band_mapping)
        """
        # Validate bands
        validation = self.validate_bands(spectral_profile, min_band_confidence)
        if not validation["can_proceed"]:
            raise ValueError(f"Missing required bands: {', '.join(validation['missing_bands'])}")
        
        band_mapping = validation["mapping"]
        band_mapping_info = validation["band_mapping_info"]
        
        # Compute
        result_array, statistics = self.compute(image_data, band_mapping, parameters, spectral_profile)
        
        # Create visualization
        visualization = self.create_visualization(result_array)
        
        # Build computed band mapping for provenance
        computed_band_mapping = {}
        for role_name, info in band_mapping_info.items():
            computed_band_mapping[role_name] = {
                "band_index": info["band_index"],
                "band_name": info["band_name"],
                "confidence": info["confidence"],
                "source": info["source"],
                "wavelength_center_nm": info.get("wavelength_center_nm"),
            }
        
        # Build result dict
        result_dict = {
            self.get_output_raster_key(): result_array,
            self.get_visualization_key(): visualization,
            "statistics": statistics.to_dict() if hasattr(statistics, 'to_dict') else statistics,
            "metadata": {
                "tool": self.name,
                "version": self.version,
                "analysis_type": self.analysis_type.value,
                "capability": self.get_capability_info(),
            }
        }
        
        return result_dict, computed_band_mapping


# ============================================================================
# Tool Registry for Extensible Analysis Architecture
# ============================================================================

class AnalysisToolRegistry:
    """Registry for managing available analysis tools."""
    
    def __init__(self):
        self._tools: Dict[str, BaseAnalysisTool] = {}
        self._capabilities: Dict[str, AnalysisCapability] = {}
    
    def register(self, tool: BaseAnalysisTool) -> None:
        """Register an analysis tool."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool
        self._capabilities[tool.name] = tool.CAPABILITY
    
    def get_tool(self, name: str) -> Optional[BaseAnalysisTool]:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def get_capability(self, name: str) -> Optional[AnalysisCapability]:
        """Get capability info for a tool."""
        return self._capabilities.get(name)
    
    def list_tools(self) -> List[Dict[str, Any]]:
        """List all registered tools with their capabilities."""
        return [
            {
                "name": name,
                "analysis_type": tool.CAPABILITY.analysis_type.value,
                "index_name": tool.CAPABILITY.index_name,
                "required_roles": [r.value for r in tool.CAPABILITY.required_roles],
                "formula": tool.CAPABILITY.formula,
                "description": tool.CAPABILITY.description,
                "limitations": tool.CAPABILITY.limitations,
                "output_range": tool.CAPABILITY.output_range,
            }
            for name, tool in self._tools.items()
        ]
    
    def find_tools_for_roles(self, available_roles: List[str]) -> List[str]:
        """Find tools that can run with the given available spectral roles."""
        available_set = set(available_roles)
        return [
            name for name, tool in self._tools.items()
            if all(role in available_set for role in tool.required_roles)
        ]
    
    def validate_analysis_request(self, tool_name: str, spectral_profile: DatasetSpectralProfile,
                                   min_confidence: float = 0.5) -> Dict[str, Any]:
        """Validate if an analysis can proceed with the given spectral profile."""
        tool = self.get_tool(tool_name)
        if not tool:
            return {"can_proceed": False, "error": f"Unknown tool: {tool_name}"}
        return tool.validate_bands(spectral_profile, min_confidence)


# Global registry instance
_tool_registry: Optional[AnalysisToolRegistry] = None


def get_tool_registry() -> AnalysisToolRegistry:
    """Get the global tool registry singleton."""
    global _tool_registry
    if _tool_registry is None:
        _tool_registry = AnalysisToolRegistry()
    return _tool_registry


def register_analysis_tool(tool: BaseAnalysisTool) -> None:
    """Register an analysis tool with the global registry."""
    get_tool_registry().register(tool)


# ============================================================================
# Backward Compatibility
# ============================================================================

BaseTool = BaseAnalysisTool


class AnalysisTool(BaseAnalysisTool):
    """Legacy-compatible base class for existing tools."""
    
    def __init__(self, name: str, required_bands: list = None):
        # Map legacy band names to spectral roles
        role_map = {
            "Red": "red",
            "Green": "green", 
            "Blue": "blue",
            "NIR": "nir",
            "SWIR1": "swir1",
            "SWIR2": "swir2",
        }
        required_roles = [role_map.get(b, b.lower()) for b in (required_bands or [])]
        super().__init__(name, name, required_roles)
        self.required_bands = required_bands or []
    
    # Legacy interface - to be implemented by subclasses
    @abstractmethod
    def execute(self, image_data: np.ndarray, metadata: Dict[str, Any], 
                parameters: Dict[str, Any] = None) -> Dict[str, Any]:
        pass
    
    def validate_input(self, image_data: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Legacy validation method."""
        available_bands = metadata.get("band_count", 0)
        if self.required_bands and available_bands < len(self.required_bands):
            return False
        return True
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        """Legacy fallback message."""
        return f"{self.name} requires specific spectral bands not available in this image."
    
    def format_result(self, result: Dict[str, Any], is_fallback: bool = False) -> Dict[str, Any]:
        """Legacy result formatting."""
        result["tool"] = self.name
        result["is_fallback"] = is_fallback
        result["uncertainty"] = "estimated" if is_fallback else "measured"
        return result