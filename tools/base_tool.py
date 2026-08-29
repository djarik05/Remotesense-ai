"""Abstract base class for all analysis tools."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import numpy as np
from core.spectral_bands import DatasetSpectralProfile, SpectralRole, create_analysis_band_mapping
from core.analysis_result import BandMapping, AnalysisParameters, AnalysisStatistics


class BaseAnalysisTool(ABC):
    """Abstract base class for scientific analysis tools with provenance tracking."""
    
    def __init__(self, name: str, analysis_type: str, required_roles: list = None):
        self.name = name
        self.analysis_type = analysis_type  # e.g., "ndvi", "ndwi"
        self.required_roles = required_roles or []  # List of SpectralRole values
        self.version = "1.0.0"
    
    @abstractmethod
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int], 
                parameters: AnalysisParameters = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute the core computation.
        
        Args:
            image_data: Full image array (H, W, C)
            band_mapping: Dict mapping role -> band_index (0-based)
            parameters: Analysis parameters
            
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
    
    @abstractmethod
    def create_visualization(self, result_array: np.ndarray) -> np.ndarray:
        """Create RGB visualization from result array. Returns uint8 RGB array."""
        pass
    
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
                "analysis_type": self.analysis_type,
            }
        }
        
        return result_dict, computed_band_mapping


# Backward compatibility aliases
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