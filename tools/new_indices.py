"""EVI (Enhanced Vegetation Index) analysis tool for remote sensing."""
from typing import Dict, Any, Optional, Tuple
import numpy as np
import cv2
from tools.base_tool import BaseAnalysisTool, register_analysis_tool, AnalysisCapability
from core.analysis_result import AnalysisParameters, AnalysisStatistics
from core.analysis_result import AnalysisType
from core.spectral_bands import SpectralRole, DatasetSpectralProfile
from visualization import normalize_for_display


class EVITool(BaseAnalysisTool):
    """Tool for calculating EVI (Enhanced Vegetation Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.EVI,
        index_name="EVI",
        formula="2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)",
        required_roles=[SpectralRole.RED, SpectralRole.NIR, SpectralRole.BLUE],
        description="Enhanced Vegetation Index with improved sensitivity to high biomass and reduced atmospheric influence (Huete et al. 2002)",
        limitations=[
            "Requires Red, NIR, and Blue spectral bands",
            "Coefficients optimized for MODIS sensor; may need adjustment for other sensors",
            "Blue band used for aerosol correction - requires accurate atmospheric correction",
            "Can produce values outside [-1, 1] range in extreme conditions"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_RdYlGn if hasattr(cv2, 'COLORMAP_RdYlGn') else cv2.COLORMAP_JET,
        classification_thresholds={
            "non_vegetated": (-1.0, 0.1),
            "sparse_vegetation": (0.1, 0.25),
            "moderate_vegetation": (0.25, 0.4),
            "dense_vegetation": (0.4, 1.0),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "evi_data"
    
    def get_visualization_key(self) -> str:
        return "evi_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute EVI calculation on image data.
        
        EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
        """
        red_idx = band_mapping.get("red")
        nir_idx = band_mapping.get("nir")
        blue_idx = band_mapping.get("blue")
        
        if red_idx is None or nir_idx is None or blue_idx is None:
            raise ValueError("Missing red, nir, or blue band mapping")
        
        # Ensure image_data is in (H, W, C) format
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract bands
        red_band = image_data[:, :, red_idx].astype(np.float32)
        nir_band = image_data[:, :, nir_idx].astype(np.float32)
        blue_band = image_data[:, :, blue_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = parameters.custom_params.get("nodata") if parameters else None
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                red_band = np.where(red_band == nodata_val, np.nan, red_band)
                nir_band = np.where(nir_band == nodata_val, np.nan, nir_band)
                blue_band = np.where(blue_band == nodata_val, np.nan, blue_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate EVI: 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
        denominator = nir_band + 6.0 * red_band - 7.5 * blue_band + 1.0
        
        # Avoid division by zero
        evi = np.full_like(red_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(red_band) & ~np.isnan(nir_band) & ~np.isnan(blue_band)
        evi[valid_mask] = 2.5 * (nir_band[valid_mask] - red_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to reasonable range (EVI can exceed [-1, 1] in extreme cases)
        evi = np.clip(evi, -1.0, 1.0)
        
        # Compute statistics on valid pixels
        valid_pixels = evi[~np.isnan(evi)]
        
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
                total_pixels=int(evi.size),
                nodata_pixel_count=int(np.sum(np.isnan(evi))),
                coverage_percentage=float(len(valid_pixels) / evi.size * 100),
            )
            
            # Vegetation classification
            veg_pixels = np.sum(valid_pixels > 0.25)
            sparse_pixels = np.sum((valid_pixels > 0.1) & (valid_pixels <= 0.25))
            non_veg_pixels = len(valid_pixels) - veg_pixels - sparse_pixels
            
            stats.vegetation_percentage = float(veg_pixels / len(valid_pixels) * 100)
            stats.custom_classification = {
                "sparse_vegetation_percentage": float(sparse_pixels / len(valid_pixels) * 100),
                "non_vegetated_percentage": float(non_veg_pixels / len(valid_pixels) * 100),
            }
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(evi.size),
                nodata_pixel_count=int(evi.size),
                coverage_percentage=0.0,
            )
        
        return evi, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"EVI calculation requires Red, NIR, and Blue spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute EVI without appropriate multispectral data.")


register_analysis_tool(EVITool())


"""SAVI (Soil-Adjusted Vegetation Index) analysis tool for remote sensing."""


class SAVITool(BaseAnalysisTool):
    """Tool for calculating SAVI (Soil-Adjusted Vegetation Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.SAVI,
        index_name="SAVI",
        formula="(NIR - Red) / (NIR + Red + L) * (1 + L), where L=0.5 (default)",
        required_roles=[SpectralRole.RED, SpectralRole.NIR],
        description="Soil-Adjusted Vegetation Index minimizing soil brightness influences (Huete 1988)",
        limitations=[
            "Requires Red and NIR spectral bands",
            "Soil adjustment factor L typically 0.5 for intermediate vegetation; 0 for dense, 1 for sparse",
            "Less sensitive to soil background than NDVI but requires parameter tuning",
            "May still saturate at high biomass"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_RdYlGn if hasattr(cv2, 'COLORMAP_RdYlGn') else cv2.COLORMAP_JET,
        classification_thresholds={
            "bare_soil": (-1.0, 0.1),
            "sparse_vegetation": (0.1, 0.3),
            "moderate_vegetation": (0.3, 0.5),
            "dense_vegetation": (0.5, 1.0),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "savi_data"
    
    def get_visualization_key(self) -> str:
        return "savi_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute SAVI calculation on image data.
        
        SAVI = (NIR - Red) / (NIR + Red + L) * (1 + L)
        """
        red_idx = band_mapping.get("red")
        nir_idx = band_mapping.get("nir")
        
        if red_idx is None or nir_idx is None:
            raise ValueError("Missing red or nir band mapping")
        
        # Get soil adjustment factor L (default 0.5)
        L = parameters.soil_adjustment_factor if parameters else 0.5
        
        # Ensure image_data is in (H, W, C) format
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract bands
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
        
        # Calculate SAVI: (NIR - Red) / (NIR + Red + L) * (1 + L)
        denominator = nir_band + red_band + L
        
        savi = np.full_like(red_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(red_band) & ~np.isnan(nir_band)
        savi[valid_mask] = (nir_band[valid_mask] - red_band[valid_mask]) / denominator[valid_mask] * (1 + L)
        
        # Clip to valid range
        savi = np.clip(savi, -1.0, 1.0)
        
        # Compute statistics
        valid_pixels = savi[~np.isnan(savi)]
        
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
                total_pixels=int(savi.size),
                nodata_pixel_count=int(np.sum(np.isnan(savi))),
                coverage_percentage=float(len(valid_pixels) / savi.size * 100),
            )
            
            veg_pixels = np.sum(valid_pixels > 0.3)
            bare_pixels = np.sum(valid_pixels <= 0.1)
            other_pixels = len(valid_pixels) - veg_pixels - bare_pixels
            
            stats.vegetation_percentage = float(veg_pixels / len(valid_pixels) * 100)
            stats.bare_percentage = float(bare_pixels / len(valid_pixels) * 100)
            stats.custom_classification = {
                "transitional_percentage": float(other_pixels / len(valid_pixels) * 100),
            }
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(savi.size),
                nodata_pixel_count=int(savi.size),
                coverage_percentage=0.0,
            )
        
        return savi, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"SAVI calculation requires Red and NIR spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute SAVI without appropriate multispectral data.")


register_analysis_tool(SAVITool())


"""VARI (Visible Atmospherically Resistant Index) analysis tool for remote sensing."""


class VARITool(BaseAnalysisTool):
    """Tool for calculating VARI (Visible Atmospherically Resistant Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.VARI,
        index_name="VARI",
        formula="(Green - Red) / (Green + Red - Blue)",
        required_roles=[SpectralRole.RED, SpectralRole.GREEN, SpectralRole.BLUE],
        description="Visible Atmospherically Resistant Index - vegetation proxy using only visible bands (Gitelson et al. 2002)",
        limitations=[
            "Uses only visible bands (RGB) - no NIR required",
            "Not a true vegetation index - proxy for vegetation fraction",
            "Sensitive to atmospheric effects and soil brightness",
            "Cannot distinguish vegetation types or health status",
            "Values typically range from -1 to 1 but not directly comparable to NDVI"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_RdYlGn if hasattr(cv2, 'COLORMAP_RdYlGn') else cv2.COLORMAP_JET,
        classification_thresholds={
            "non_vegetated": (-1.0, 0.0),
            "sparse_vegetation": (0.0, 0.2),
            "moderate_vegetation": (0.2, 0.4),
            "dense_vegetation": (0.4, 1.0),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "vari_data"
    
    def get_visualization_key(self) -> str:
        return "vari_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute VARI calculation on image data.
        
        VARI = (Green - Red) / (Green + Red - Blue)
        """
        red_idx = band_mapping.get("red")
        green_idx = band_mapping.get("green")
        blue_idx = band_mapping.get("blue")
        
        if red_idx is None or green_idx is None or blue_idx is None:
            raise ValueError("Missing red, green, or blue band mapping")
        
        # Ensure image_data is in (H, W, C) format
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract bands
        red_band = image_data[:, :, red_idx].astype(np.float32)
        green_band = image_data[:, :, green_idx].astype(np.float32)
        blue_band = image_data[:, :, blue_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = parameters.custom_params.get("nodata") if parameters else None
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                red_band = np.where(red_band == nodata_val, np.nan, red_band)
                green_band = np.where(green_band == nodata_val, np.nan, green_band)
                blue_band = np.where(blue_band == nodata_val, np.nan, blue_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate VARI: (Green - Red) / (Green + Red - Blue)
        denominator = green_band + red_band - blue_band
        
        vari = np.full_like(red_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(red_band) & ~np.isnan(green_band) & ~np.isnan(blue_band)
        vari[valid_mask] = (green_band[valid_mask] - red_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid range
        vari = np.clip(vari, -1.0, 1.0)
        
        # Compute statistics
        valid_pixels = vari[~np.isnan(vari)]
        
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
                total_pixels=int(vari.size),
                nodata_pixel_count=int(np.sum(np.isnan(vari))),
                coverage_percentage=float(len(valid_pixels) / vari.size * 100),
            )
            
            veg_pixels = np.sum(valid_pixels > 0.2)
            non_veg_pixels = len(valid_pixels) - veg_pixels
            
            stats.vegetation_percentage = float(veg_pixels / len(valid_pixels) * 100)
            stats.custom_classification = {
                "non_vegetated_percentage": float(non_veg_pixels / len(valid_pixels) * 100),
            }
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(vari.size),
                nodata_pixel_count=int(vari.size),
                coverage_percentage=0.0,
            )
        
        return vari, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"VARI calculation requires Red, Green, and Blue spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute VARI without appropriate multispectral data.")


register_analysis_tool(VARITool())


"""NDBI (Normalized Difference Built-up Index) analysis tool for remote sensing."""


class NDBITool(BaseAnalysisTool):
    """Tool for calculating NDBI (Normalized Difference Built-up Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.NDBI,
        index_name="NDBI",
        formula="(SWIR1 - NIR) / (SWIR1 + NIR)",
        required_roles=[SpectralRole.NIR, SpectralRole.SWIR1],
        description="Normalized Difference Built-up Index for urban/built-up area detection (Zha et al. 2003)",
        limitations=[
            "Requires NIR and SWIR1 spectral bands",
            "Can be confused by bare soil and dry vegetation",
            "Threshold for built-up detection varies by region and sensor",
            "Best used with complementary indices for urban mapping"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_HOT if hasattr(cv2, 'COLORMAP_HOT') else cv2.COLORMAP_JET,
        classification_thresholds={
            "non_builtup": (-1.0, 0.0),
            "transitional": (0.0, 0.1),
            "builtup": (0.1, 1.0),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "ndbi_data"
    
    def get_visualization_key(self) -> str:
        return "ndbi_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute NDBI calculation on image data.
        
        NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
        """
        nir_idx = band_mapping.get("nir")
        swir1_idx = band_mapping.get("swir1")
        
        if nir_idx is None or swir1_idx is None:
            raise ValueError("Missing nir or swir1 band mapping")
        
        # Ensure image_data is in (H, W, C) format
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract bands
        nir_band = image_data[:, :, nir_idx].astype(np.float32)
        swir1_band = image_data[:, :, swir1_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = parameters.custom_params.get("nodata") if parameters else None
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                nir_band = np.where(nir_band == nodata_val, np.nan, nir_band)
                swir1_band = np.where(swir1_band == nodata_val, np.nan, swir1_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate NDBI: (SWIR1 - NIR) / (SWIR1 + NIR)
        denominator = swir1_band + nir_band
        
        ndbi = np.full_like(nir_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(nir_band) & ~np.isnan(swir1_band)
        ndbi[valid_mask] = (swir1_band[valid_mask] - nir_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid range
        ndbi = np.clip(ndbi, -1.0, 1.0)
        
        # Compute statistics
        valid_pixels = ndbi[~np.isnan(ndbi)]
        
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
                total_pixels=int(ndbi.size),
                nodata_pixel_count=int(np.sum(np.isnan(ndbi))),
                coverage_percentage=float(len(valid_pixels) / ndbi.size * 100),
            )
            
            builtup_pixels = np.sum(valid_pixels > 0.1)
            non_builtup_pixels = len(valid_pixels) - builtup_pixels
            
            stats.built_up_percentage = float(builtup_pixels / len(valid_pixels) * 100)
            stats.custom_classification = {
                "non_builtup_percentage": float(non_builtup_pixels / len(valid_pixels) * 100),
            }
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(ndbi.size),
                nodata_pixel_count=int(ndbi.size),
                coverage_percentage=0.0,
            )
        
        return ndbi, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"NDBI calculation requires NIR and SWIR1 spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute NDBI without appropriate multispectral data.")


register_analysis_tool(NDBITool())


"""NDSI (Normalized Difference Snow Index) analysis tool for remote sensing."""


class NDSITool(BaseAnalysisTool):
    """Tool for calculating NDSI (Normalized Difference Snow Index)."""
    
    CAPABILITY = AnalysisCapability(
        analysis_type=AnalysisType.NDSI,
        index_name="NDSI",
        formula="(Green - SWIR1) / (Green + SWIR1)",
        required_roles=[SpectralRole.GREEN, SpectralRole.SWIR1],
        description="Normalized Difference Snow Index for snow/ice cover mapping (Hall et al. 1995)",
        limitations=[
            "Requires Green and SWIR1 spectral bands",
            "Can be confused by bright clouds and salt flats",
            "Threshold typically > 0.4 for snow but varies by sensor",
            "Topographic shadows can cause false snow detection"
        ],
        output_range=(-1.0, 1.0),
        default_visualization_colormap=cv2.COLORMAP_WINTER if hasattr(cv2, 'COLORMAP_WINTER') else cv2.COLORMAP_JET,
        classification_thresholds={
            "no_snow": (-1.0, 0.0),
            "partial_snow": (0.0, 0.4),
            "snow_ice": (0.4, 1.0),
        }
    )
    
    def get_output_raster_key(self) -> str:
        return "ndsi_data"
    
    def get_visualization_key(self) -> str:
        return "ndsi_visualization"
    
    def compute(self, image_data: np.ndarray, band_mapping: Dict[str, int],
                parameters: AnalysisParameters = None, spectral_profile: DatasetSpectralProfile = None) -> Tuple[np.ndarray, AnalysisStatistics]:
        """
        Execute NDSI calculation on image data.
        
        NDSI = (Green - SWIR1) / (Green + SWIR1)
        """
        green_idx = band_mapping.get("green")
        swir1_idx = band_mapping.get("swir1")
        
        if green_idx is None or swir1_idx is None:
            raise ValueError("Missing green or swir1 band mapping")
        
        # Ensure image_data is in (H, W, C) format
        if (len(image_data.shape) == 3 and 
            image_data.shape[0] <= 15 and 
            image_data.shape[1] > image_data.shape[0] and 
            image_data.shape[2] > image_data.shape[0]):
            image_data = np.transpose(image_data, (1, 2, 0))
        
        # Extract bands
        green_band = image_data[:, :, green_idx].astype(np.float32)
        swir1_band = image_data[:, :, swir1_idx].astype(np.float32)
        
        # Handle nodata values
        nodata_value = parameters.custom_params.get("nodata") if parameters else None
        if nodata_value is not None:
            try:
                nodata_val = float(nodata_value)
                green_band = np.where(green_band == nodata_val, np.nan, green_band)
                swir1_band = np.where(swir1_band == nodata_val, np.nan, swir1_band)
            except (ValueError, TypeError):
                pass
        
        # Calculate NDSI: (Green - SWIR1) / (Green + SWIR1)
        denominator = green_band + swir1_band
        
        ndsi = np.full_like(green_band, np.nan, dtype=np.float32)
        valid_mask = (denominator != 0) & ~np.isnan(green_band) & ~np.isnan(swir1_band)
        ndsi[valid_mask] = (green_band[valid_mask] - swir1_band[valid_mask]) / denominator[valid_mask]
        
        # Clip to valid range
        ndsi = np.clip(ndsi, -1.0, 1.0)
        
        # Compute statistics
        valid_pixels = ndsi[~np.isnan(ndsi)]
        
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
                total_pixels=int(ndsi.size),
                nodata_pixel_count=int(np.sum(np.isnan(ndsi))),
                coverage_percentage=float(len(valid_pixels) / ndsi.size * 100),
            )
            
            snow_pixels = np.sum(valid_pixels > 0.4)
            partial_pixels = np.sum((valid_pixels > 0) & (valid_pixels <= 0.4))
            no_snow_pixels = np.sum(valid_pixels <= 0)
            
            stats.snow_ice_percentage = float(snow_pixels / len(valid_pixels) * 100)
            stats.custom_classification = {
                "partial_snow_percentage": float(partial_pixels / len(valid_pixels) * 100),
                "no_snow_percentage": float(no_snow_pixels / len(valid_pixels) * 100),
            }
        else:
            stats = AnalysisStatistics(
                min=None, max=None, mean=None, median=None, std=None,
                p25=None, p75=None,
                valid_pixel_count=0,
                total_pixels=int(ndsi.size),
                nodata_pixel_count=int(ndsi.size),
                coverage_percentage=0.0,
            )
        
        return ndsi, stats
    
    def get_fallback_message(self, metadata: Dict[str, Any]) -> str:
        bands = metadata.get("bands", [])
        band_names = []
        if bands and isinstance(bands[0], dict):
            band_names = [b.get("name", f"Band {b.get('index', i)}") for i, b in enumerate(bands)]
        elif bands:
            band_names = [str(b) for b in bands]
        
        return (f"NDSI calculation requires Green and SWIR1 spectral bands. "
                f"Available bands: {', '.join(band_names) if band_names else 'Unknown'}. "
                f"Cannot compute NDSI without appropriate multispectral data.")


register_analysis_tool(NDSITool())