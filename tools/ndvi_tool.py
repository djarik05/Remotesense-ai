"""NDVI analysis tool for remote sensing."""
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import cv2
from tools.base_tool import BaseAnalysisTool, AnalysisTool, register_analysis_tool, AnalysisCapability
from core.analysis_result import AnalysisParameters, AnalysisStatistics
from core.analysis_result import AnalysisType
from core.spectral_bands import SpectralRole, DatasetSpectralProfile
from visualization import normalize_for_display


class NDVITool(BaseAnalysisTool):
    """Tool for calculating NDVI (Normalized Difference Vegetation Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.NDVI,
        index_name="NDVI",
        formula="(NIR - Red) / (NIR + Red)",
        required_roles=[SpectralRole.RED, SpectralRole.NIR],
        description="Normalized Difference Vegetation Index for vegetation health assessment",
        limitations=[
            "Requires Red and NIR spectral bands",
            "Sensitive to atmospheric effects (aerosols, water vapor)",
            "Soil background can affect values in sparse vegetation",
            "Saturation at high biomass levels (NDVI > 0.7)",
            "Does not account for canopy structure or leaf angle distribution"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_RdYlGn if hasattr(cv2, 'COLORMAP_RdYlGn') else cv2.COLORMAP_JET,
        classification_thresholds={
            "water": (-1.0, 0.0),
            "bare_soil": (0.0, 0.1),
            "sparse_vegetation": (0.1, 0.3),
            "moderate_vegetation": (0.3, 0.5),
            "dense_vegetation": (0.5, 1.0),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "ndvi_data"
    
    def get_visualization_key(self) -> str:
        return "ndvi_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute NDVI calculation on image data.
        
        NDVI = (NIR - Red) / (NIR + Red)
        """
        red_idx = band_mapping.get("red")
        nir_idx = band_mapping.get("nir")
        
        if red_idx is None or nir_idx is None:
            raise ValueError("Missing red or nir band mapping")
        
        # Ensure image_data is in (H, W, C) format
        # Heuristic: if first dim is small (<= 15 channels) and other two dims are larger,
        # assume (C, H, W) format and transpose to (H, W, C)
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            # Likely (C, H, W) format, transpose to (H, W, C)
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract Red and NIR bands
        red_band = image_data[:, :, red_idx].astype(np.float32)
        nir_band = image_data[:, :, nir_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = parameters.custom_params.get("nodata") if parameters else None
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                red_band = np.where(red_band == nodata_val, np.nan, red_band)
                nir_band = np.where(nir_band == nodata_val, np.nan, nir_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate NDVI: (NIR - Red) / (NIR + Red)
        denominator = nir_band + red_band
        
        # Avoid division by zero
        ndvi = np.full_like(red_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(red_band) & ~np.isnan(nir_band)
        ndvi[valid_mask] = (nir_band[valid_mask] - red_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid NDVI range [-1, 1]
        ndvi = np.clip(ndvi, -1.0, 1.0)
        
        # Compute statistics on valid pixels
        valid_pixels = ndvi[~np.isnan(ndvi)]
        
        if len(valid_pixels) > 0:
            stats = AnalysisStatistics(
                min=float(np.min(valid_pixels)),
                max=float(np.max(valid_pixels)),
                mean=float(np.mean(valid_pixels)),
                median=float(np.median(valid_pixels)),
                std=float(np.std(valid_pixels)),
                p25=float(np.percentile(valid_pixels, 25)),
                p75=float(np.percentile(valid_pixels, 75)),
                valid_pixel_count=int(len(valid_pixels)),
                total_pixels=int(ndvi.size),
                nodata_pixel_count=int(np.sum(np.isnan(ndvi))),
                coverage_percentage=float(len(valid_pixels) / ndvi.size * 100),
            )
            
            # Vegetation classification based on NDVI thresholds
            vegetation_pixels = np.sum(valid_pixels > 0.3)
            water_pixels = np.sum(valid_pixels < 0)
            bare_pixels = len(valid_pixels) - vegetation_pixels - water_pixels
            
            stats.vegetation_percentage = float(vegetation_pixels / len(valid_pixels) * 100)
            stats.water_percentage = float(water_pixels / len(valid_pixels) * 100)
            stats.bare_percentage = float(bare_pixels / len(valid_pixels) * 100)
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(ndvi.size),
                nodata_pixel_count=int(ndvi.size),
                coverage_percentage=0.0,
                vegetation_percentage=0.0,
                water_percentage=0.0,
                bare_percentage=0.0,
            )
        
        return ndvi, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        """Get message when required bands are not available."""
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"NDVI calculation requires Red and Near-Infrared (NIR) spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute NDVI without appropriate multispectral data.")


# Register the tool
register_analysis_tool(NDVITool())


# Backward compatibility alias
class NDVIAnalysisTool(AnalysisTool):
    """Legacy NDVI tool for backward compatibility."""
    
    def __init__(self):
        super().__init__(name="ndvi", required_bands=["Red", "NIR"])
        self.red_band_aliases = {"red", "r", "band 1", "b1", "b01"}
        self.nir_band_aliases = {"nir", "near infrared", "near-infrared", "n", "band 4", "b4", "b04"}
    
    def _identify_bands(self, metadata: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
        """Identify Red and NIR band indices from metadata."""
        bands = metadata.get("bands", [])
        if not bands:
            return None, None
        
        red_idx = None
        nir_idx = None
        
        for i, band in enumerate(bands):
            if isinstance(band, dict):
                name = band.get("name", "").lower()
                description = band.get("description", "").lower()
            else:
                name = str(band).lower()
                description = ""
            
            # Check for Red band
            if red_idx is None and (name in self.red_band_aliases or 
                                     any(alias in name for alias in self.red_band_aliases) or
                                     any(alias in description for alias in self.red_band_aliases)):
                red_idx = i
            
            # Check for NIR band
            if nir_idx is None and (name in self.nir_band_aliases or
                                     any(alias in name for alias in self.nir_band_aliases) or
                                     any(alias in description for alias in self.nir_band_aliases)):
                nir_idx = i
        
        # Fallback: assume standard ordering (band 1 = Red, band 4 = NIR for 4+ band images)
        if red_idx is None or nir_idx is None:
            band_count = metadata.get("band_count", 0)
            if band_count >= 4:
                # Common ordering: Band 1=Red, Band 2=Green, Band 3=Blue, Band 4=NIR
                if red_idx is None:
                    red_idx = 0  # Band 1
                if nir_idx is None:
                    nir_idx = 3  # Band 4
            elif band_count == 3:
                # RGB only - no NIR available
                if red_idx is None:
                    red_idx = 0  # Band 1 (Red in RGB)
                # NIR not available
        
        return red_idx, nir_idx
    
    def validate_input(self, image_data: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Validate that input data has required bands for NDVI."""
        red_idx, nir_idx = self._identify_bands(metadata)
        if red_idx is None or nir_idx is None:
            return False
        
        # Check if image data has enough bands
        if len(image_data.shape) < 3:
            return False
        
        num_bands = image_data.shape[2]
        if red_idx >= num_bands or nir_idx >= num_bands:
            return False
        
        return True
    
    def execute(self, image_data: np.ndarray, metadata: Dict[str, Any], 
                parameters: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Legacy execute method for backward compatibility.
        """
        if not self.validate_input(image_data, metadata):
            raise ValueError("Image does not have required Red and NIR bands for NDVI calculation")
        
        red_idx, nir_idx = self._identify_bands(metadata)
        
        # Ensure image_data is in (H, W, C) format
        if len(image_data.shape) == 3 and image_data.shape[0] < image_data.shape[2]:
            # Likely (C, H, W) format, transpose to (H, W, C)
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract Red and NIR bands
        red_band = image_data[:, :, red_idx].astype(np.float32)
        nir_band = image_data[:, :, nir_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = metadata.get("nodata")
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                red_band = np.where(red_band == nodata_val, np.nan, red_band)
                nir_band = np.where(nir_band == nodata_val, np.nan, nir_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate NDVI: (NIR - Red) / (NIR + Red)
        denominator = nir_band + red_band
        
        # Avoid division by zero
        ndvi = np.full_like(red_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(red_band) & ~np.isnan(nir_band)
        ndvi[valid_mask] = (nir_band[valid_mask] - red_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid NDVI range [-1, 1]
        ndvi = np.clip(ndvi, -1.0, 1.0)
        
        # Compute statistics on valid pixels
        valid_pixels = ndvi[~np.isnan(ndvi)]
        
        if len(valid_pixels) > 0:
            stats = {
                "min": float(np.min(valid_pixels)),
                "max": float(np.max(valid_pixels)),
                "mean": float(np.mean(valid_pixels)),
                "median": float(np.median(valid_pixels)),
                "std": float(np.std(valid_pixels)),
                "valid_pixel_count": int(len(valid_pixels)),
                "total_pixels": int(ndvi.size),
                "nodata_pixel_count": int(np.sum(np.isnan(ndvi))),
            }
            
            # Vegetation classification based on NDVI thresholds
            vegetation_pixels = np.sum(valid_pixels > 0.3)
            water_pixels = np.sum(valid_pixels < 0)
            bare_pixels = len(valid_pixels) - vegetation_pixels - water_pixels
            
            stats["vegetation_percentage"] = float(vegetation_pixels / len(valid_pixels) * 100)
            stats["water_percentage"] = float(water_pixels / len(valid_pixels) * 100)
            stats["bare_percentage"] = float(bare_pixels / len(valid_pixels) * 100)
        else:
            stats = {
                "min": None, "max": None, "mean": None, "median": None, "std": None,
                "valid_pixel_count": 0,
                "total_pixels": int(ndvi.size),
                "nodata_pixel_count": int(ndvi.size),
                "vegetation_percentage": 0.0,
                "water_percentage": 0.0,
                "bare_percentage": 0.0,
            }
        
        return {
            "ndvi_data": ndvi,
            "statistics": stats,
            "red_band_index": red_idx,
            "nir_band_index": nir_idx,
            "metadata": {
                "tool": self.name,
                "band_mapping": {
                    "red": red_idx,
                    "nir": nir_idx
                }
            }
        }
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        """Get message when required bands are not available."""
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"NDVI calculation requires Red and Near-Infrared (NIR) spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute NDVI without appropriate multispectral data.")