"""NDWI (Normalized Difference Water Index) analysis tool for remote sensing."""
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import cv2
from tools.base_tool import BaseAnalysisTool, AnalysisTool, register_analysis_tool, AnalysisCapability
from core.analysis_result import AnalysisParameters, AnalysisStatistics
from core.analysis_result import AnalysisType
from core.spectral_bands import SpectralRole, DatasetSpectralProfile
from visualization import normalize_for_display


class NDWITool(BaseAnalysisTool):
    """Tool for calculating NDWI (Normalized Difference Water Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.NDWI,
        index_name="NDWI",
        formula="(Green - NIR) / (Green + NIR)  [McFeeters 1996]",
        required_roles=[SpectralRole.GREEN, SpectralRole.NIR],
        description="Normalized Difference Water Index for water body detection (McFeeters 1996)",
        limitations=[
            "Requires Green and NIR spectral bands",
            "Can be confused by built-up areas and soil moisture",
            "Less effective for turbid water detection",
            "Vegetation can produce similar values to water"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_BrBG if hasattr(cv2, 'COLORMAP_BrBG') else cv2.COLORMAP_JET,
        classification_thresholds={
            "water": (0.0, 1.0),
            "moist_vegetation": (-0.2, 0.0),
            "dry_soil_builtup": (-1.0, -0.2),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "ndwi_data"
    
    def get_visualization_key(self) -> str:
        return "ndwi_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute NDWI/MNDWI calculation on image data.
        
        NDWI = (Green - NIR) / (Green + NIR)  [McFeeters 1996]
        MNDWI = (Green - SWIR) / (Green + SWIR)  [Xu 2006] - better for water detection
        """
        green_idx = band_mapping.get("green")
        
        # Determine if using MNDWI (SWIR) or standard NDWI (NIR)
        use_mndwi = parameters.custom_params.get("use_mndwi", False) if parameters else False
        index_type = "MNDWI" if use_mndwi else "NDWI"
        
        # Get the appropriate band index for the second band
        if use_mndwi:
            second_idx = band_mapping.get("swir1")
            second_band_name = "swir1"
            # If SWIR1 not in band_mapping, try to get it from spectral_profile
            if second_idx is None and spectral_profile is not None:
                swir1_band = spectral_profile.get_band_by_role(SpectralRole.SWIR1)
                if swir1_band is not None:
                    second_idx = swir1_band.index - 1  # Convert to 0-based
                    second_band_name = "swir1"
        else:
            second_idx = band_mapping.get("nir")
            second_band_name = "nir"
        
        if green_idx is None or second_idx is None:
            raise ValueError(f"Missing green or {second_band_name} band mapping")
        
        # Ensure image_data is in (H, W, C) format
        # Heuristic: if first dim is small (<= 15 channels) and other two dims are larger,
        # assume (C, H, W) format and transpose to (H, W, C)
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            # Likely (C, H, W) format, transpose to (H, W, C)
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract Green and NIR/SWIR bands
        green_band = image_data[:, :, green_idx].astype(np.float32)
        second_band = image_data[:, :, second_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = parameters.custom_params.get("nodata") if parameters else None
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                green_band = np.where(green_band == nodata_val, np.nan, green_band)
                second_band = np.where(second_band == nodata_val, np.nan, second_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate NDWI/MNDWI: (Green - Second) / (Green + Second)
        denominator = green_band + second_band
        
        # Avoid division by zero
        ndwi = np.full_like(green_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(green_band) & ~np.isnan(second_band)
        ndwi[valid_mask] = (green_band[valid_mask] - second_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid range [-1, 1]
        ndwi = np.clip(ndwi, -1.0, 1.0)
        
        # Compute statistics on valid pixels
        valid_pixels = ndwi[~np.isnan(ndwi)]
        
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
                total_pixels=int(ndwi.size),
                nodata_pixel_count=int(np.sum(np.isnan(ndwi))),
                coverage_percentage=float(len(valid_pixels) / ndwi.size * 100),
            )
            
            # Water classification based on NDWI thresholds
            # NDWI > 0 generally indicates water
            water_pixels = np.sum(valid_pixels > 0)
            vegetation_pixels = np.sum((valid_pixels <= 0) & (valid_pixels > -0.2))
            bare_pixels = len(valid_pixels) - water_pixels - vegetation_pixels
            
            stats.water_percentage = float(water_pixels / len(valid_pixels) * 100)
            stats.vegetation_percentage = float(vegetation_pixels / len(valid_pixels) * 100)
            stats.bare_percentage = float(bare_pixels / len(valid_pixels) * 100)
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(ndwi.size),
                nodata_pixel_count=int(ndwi.size),
                coverage_percentage=0.0,
                water_percentage=0.0,
                vegetation_percentage=0.0,
                bare_percentage=0.0,
            )
        
        # Store index type in stats for reference
        stats.custom_classification = {"index_type": index_type}
        
        return ndwi, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        """Get message when required bands are not available."""
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"NDWI calculation requires Green and Near-Infrared (NIR) or SWIR spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute NDWI without appropriate multispectral data.")


# Register the tool
register_analysis_tool(NDWITool())


# Backward compatibility alias
class NDWIAnalysisTool(AnalysisTool):
    """Legacy NDWI tool for backward compatibility."""
    
    def __init__(self):
        super().__init__(name="ndwi", required_bands=["Green", "NIR"])
        self.green_band_aliases = {"green", "g", "band 2", "b2", "b02"}
        self.nir_band_aliases = {"nir", "near infrared", "near-infrared", "n", "band 4", "b4", "b04"}
        self.swir_band_aliases = {"swir", "shortwave infrared", "short-wave infrared", "band 5", "b5", "b05", "band 6", "b6", "b06"}
    
    def _identify_bands(self, metadata: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
        """
        Identify Green and NIR/SWIR band indices from metadata.
        Returns (green_index, nir_index) as 0-based indices, or (None, None) if not found.
        """
        bands = metadata.get("bands", [])
        if not bands:
            return None, None
        
        green_idx = None
        nir_idx = None
        
        for i, band in enumerate(bands):
            if isinstance(band, dict):
                name = band.get("name", "").lower()
                description = band.get("description", "").lower()
            else:
                name = str(band).lower()
                description = ""
            
            # Check for Green band
            if green_idx is None and (name in self.green_band_aliases or 
                                       any(alias in name for alias in self.green_band_aliases) or
                                       any(alias in description for alias in self.green_band_aliases)):
                green_idx = i
            
            # Check for NIR band (preferred) or SWIR (alternative for MNDWI)
            if nir_idx is None and (name in self.nir_band_aliases or
                                     any(alias in name for alias in self.nir_band_aliases) or
                                     any(alias in description for alias in self.nir_band_aliases)):
                nir_idx = i
            elif nir_idx is None and (name in self.swir_band_aliases or
                                       any(alias in name for alias in self.swir_band_aliases) or
                                       any(alias in description for alias in self.swir_band_aliases)):
                nir_idx = i
        
        # Fallback: assume standard ordering for common satellite data
        if green_idx is None or nir_idx is None:
            band_count = metadata.get("band_count", 0)
            if band_count >= 4:
                # Common ordering: Band 1=Red, Band 2=Green, Band 3=Blue, Band 4=NIR
                if green_idx is None:
                    green_idx = 1  # Band 2
                if nir_idx is None:
                    nir_idx = 3  # Band 4 (NIR)
            elif band_count == 3:
                # RGB only - Green available but no NIR/SWIR
                if green_idx is None:
                    green_idx = 1  # Band 2 (Green in RGB)
                # NIR not available
        
        return green_idx, nir_idx
    
    def validate_input(self, image_data: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """Validate that input data has required bands for NDWI."""
        green_idx, nir_idx = self._identify_bands(metadata)
        if green_idx is None or nir_idx is None:
            return False
        
        # Check if image data has enough bands
        if len(image_data.shape) < 3:
            return False
        
        num_bands = image_data.shape[2]
        if green_idx >= num_bands or nir_idx >= num_bands:
            return False
        
        return True
    
    def execute(self, image_data: np.ndarray, metadata: Dict[str, Any], 
                parameters: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Legacy execute method for backward compatibility.
        
        NDWI = (Green - NIR) / (Green + NIR)  [McFeeters 1996]
        MNDWI = (Green - SWIR) / (Green + SWIR)  [Xu 2006] - better for water detection
        """
        if not self.validate_input(image_data, metadata):
            raise ValueError("Image does not have required Green and NIR/SWIR bands for NDWI calculation")
        
        green_idx, nir_idx = self._identify_bands(metadata)
        
        # Determine if using MNDWI (SWIR) or standard NDWI (NIR)
        use_mndwi = parameters.get("use_mndwi", False) if parameters else False
        index_type = "MNDWI" if use_mndwi else "NDWI"
        
        # Ensure image_data is in (H, W, C) format
        if len(image_data.shape) == 3 and image_data.shape[0] < image_data.shape[2]:
            # Likely (C, H, W) format, transpose to (H, W, C)
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract Green and NIR/SWIR bands
        green_band = image_data[:, :, green_idx].astype(np.float32)
        nir_band = image_data[:, :, nir_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = metadata.get("nodata")
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                green_band = np.where(green_band == nodata_val, np.nan, green_band)
                nir_band = np.where(nir_band == nodata_val, np.nan, nir_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate NDWI/MNDWI: (Green - NIR) / (Green + NIR)
        denominator = green_band + nir_band
        
        # Avoid division by zero
        ndwi = np.full_like(green_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(green_band) & ~np.isnan(nir_band)
        ndwi[valid_mask] = (green_band[valid_mask] - nir_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid range [-1, 1]
        ndwi = np.clip(ndwi, -1.0, 1.0)
        
        # Compute statistics on valid pixels
        valid_pixels = ndwi[~np.isnan(ndwi)]
        
        if len(valid_pixels) > 0:
            stats = {
                "min": float(np.min(valid_pixels)),
                "max": float(np.max(valid_pixels)),
                "mean": float(np.mean(valid_pixels)),
                "median": float(np.median(valid_pixels)),
                "std": float(np.std(valid_pixels)),
                "valid_pixel_count": int(len(valid_pixels)),
                "total_pixels": int(ndwi.size),
                "nodata_pixel_count": int(np.sum(np.isnan(ndwi))),
            }
            
            # Water classification based on NDWI thresholds
            # NDWI > 0 generally indicates water
            water_pixels = np.sum(valid_pixels > 0)
            vegetation_pixels = np.sum((valid_pixels <= 0) & (valid_pixels > -0.2))
            bare_pixels = len(valid_pixels) - water_pixels - vegetation_pixels
            
            stats["water_percentage"] = float(water_pixels / len(valid_pixels) * 100)
            stats["vegetation_percentage"] = float(vegetation_pixels / len(valid_pixels) * 100)
            stats["bare_percentage"] = float(bare_pixels / len(valid_pixels) * 100)
        else:
            stats = {
                "min": None, "max": None, "mean": None, "median": None, "std": None,
                "valid_pixel_count": 0,
                "total_pixels": int(ndwi.size),
                "nodata_pixel_count": int(ndwi.size),
                "water_percentage": 0.0,
                "vegetation_percentage": 0.0,
                "bare_percentage": 0.0,
            }
        
        return {
            "ndwi_data": ndwi,
            "statistics": stats,
            "green_band_index": green_idx,
            "nir_band_index": nir_idx,
            "index_type": index_type,
            "metadata": {
                "tool": self.name,
                "band_mapping": {
                    "green": green_idx,
                    "nir_swir": nir_idx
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
        
        return (f"NDWI calculation requires Green and Near-Infrared (NIR) or SWIR spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute NDWI without appropriate multispectral data.")