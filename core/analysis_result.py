"""Analysis result data model for scientific remote sensing computations."""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum
from datetime import datetime, timezone
import uuid


class AnalysisStatus(Enum):
    """Processing status for analysis operations."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AnalysisType(Enum):
    """Types of scientific analysis supported."""
    NDVI = "ndvi"
    NDWI = "ndwi"
    MNDWI = "mndwi"
    EVI = "evi"
    SAVI = "savi"
    VARI = "vari"
    NDBI = "ndbi"
    NDSI = "ndsi"
    LAND_COVER = "land_cover"
    WATER_DETECTION = "water_detection"
    CUSTOM = "custom"


@dataclass
class BandMapping:
    """Records which bands were used for an analysis."""
    role: str  # e.g., "red", "nir", "green"
    band_index: int  # 0-based index in the source image
    band_name: str
    wavelength_center_nm: Optional[float] = None
    confidence: float = 1.0
    source: str = "unknown"  # "metadata", "config", "inferred", "user"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "band_index": self.band_index,
            "band_name": self.band_name,
            "wavelength_center_nm": self.wavelength_center_nm,
            "confidence": self.confidence,
            "source": self.source,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BandMapping":
        return cls(
            role=data.get("role", ""),
            band_index=data.get("band_index", 0),
            band_name=data.get("band_name", ""),
            wavelength_center_nm=data.get("wavelength_center_nm"),
            confidence=data.get("confidence", 1.0),
            source=data.get("source", "unknown"),
        )


@dataclass
class AnalysisParameters:
    """Parameters used for an analysis computation."""
    # Common parameters
    nodata_handling: str = "ignore"  # "ignore", "mask", "interpolate"
    clip_range: Optional[List[float]] = None  # [min, max] for output clipping
    
    # Index-specific parameters
    use_mndwi: bool = False  # For NDWI tool
    soil_adjustment_factor: float = 0.5  # For SAVI
    blue_band_weight: float = 1.0  # For EVI
    
    # Custom parameters
    custom_params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodata_handling": self.nodata_handling,
            "clip_range": self.clip_range,
            "use_mndwi": self.use_mndwi,
            "soil_adjustment_factor": self.soil_adjustment_factor,
            "blue_band_weight": self.blue_band_weight,
            "custom_params": self.custom_params,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisParameters":
        return cls(
            nodata_handling=data.get("nodata_handling", "ignore"),
            clip_range=data.get("clip_range"),
            use_mndwi=data.get("use_mndwi", False),
            soil_adjustment_factor=data.get("soil_adjustment_factor", 0.5),
            blue_band_weight=data.get("blue_band_weight", 1.0),
            custom_params=data.get("custom_params", {}),
        )


@dataclass
class AnalysisStatistics:
    """Statistical summary of analysis results."""
    # Basic statistics
    min: Optional[float] = None
    max: Optional[float] = None
    mean: Optional[float] = None
    median: Optional[float] = None
    std: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    
    # Pixel counts
    valid_pixel_count: int = 0
    total_pixels: int = 0
    nodata_pixel_count: int = 0
    coverage_percentage: float = 0.0
    
    # Classification percentages (index-specific)
    vegetation_percentage: Optional[float] = None
    water_percentage: Optional[float] = None
    bare_percentage: Optional[float] = None
    built_up_percentage: Optional[float] = None
    snow_ice_percentage: Optional[float] = None
    
    # Custom classification
    custom_classification: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "min": self.min,
            "max": self.max,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "p25": self.p25,
            "p75": self.p75,
            "valid_pixel_count": self.valid_pixel_count,
            "total_pixels": self.total_pixels,
            "nodata_pixel_count": self.nodata_pixel_count,
            "coverage_percentage": self.coverage_percentage,
        }
        
        # Add classification percentages if present
        if self.vegetation_percentage is not None:
            result["vegetation_percentage"] = self.vegetation_percentage
        if self.water_percentage is not None:
            result["water_percentage"] = self.water_percentage
        if self.bare_percentage is not None:
            result["bare_percentage"] = self.bare_percentage
        if self.built_up_percentage is not None:
            result["built_up_percentage"] = self.built_up_percentage
        if self.snow_ice_percentage is not None:
            result["snow_ice_percentage"] = self.snow_ice_percentage
        if self.custom_classification:
            result["custom_classification"] = self.custom_classification
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisStatistics":
        return cls(
            min=data.get("min"),
            max=data.get("max"),
            mean=data.get("mean"),
            median=data.get("median"),
            std=data.get("std"),
            p25=data.get("p25"),
            p75=data.get("p75"),
            valid_pixel_count=data.get("valid_pixel_count", 0),
            total_pixels=data.get("total_pixels", 0),
            nodata_pixel_count=data.get("nodata_pixel_count", 0),
            coverage_percentage=data.get("coverage_percentage", 0.0),
            vegetation_percentage=data.get("vegetation_percentage"),
            water_percentage=data.get("water_percentage"),
            bare_percentage=data.get("bare_percentage"),
            built_up_percentage=data.get("built_up_percentage"),
            snow_ice_percentage=data.get("snow_ice_percentage"),
            custom_classification=data.get("custom_classification", {}),
        )


@dataclass
class AnalysisArtifact:
    """Reference to a generated analysis artifact in storage."""
    storage_path: str
    artifact_type: str  # "raster", "visualization", "mask", "overlay", "chart"
    format: str  # "geotiff", "png", "jpg", "npz"
    description: str = ""
    size_bytes: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    crs: Optional[str] = None
    bounds: Optional[str] = None
    transform: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "storage_path": self.storage_path,
            "artifact_type": self.artifact_type,
            "format": self.format,
            "description": self.description,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "crs": self.crs,
            "bounds": self.bounds,
            "transform": self.transform,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisArtifact":
        return cls(
            storage_path=data.get("storage_path", ""),
            artifact_type=data.get("artifact_type", "raster"),
            format=data.get("format", "geotiff"),
            description=data.get("description", ""),
            size_bytes=data.get("size_bytes"),
            width=data.get("width"),
            height=data.get("height"),
            crs=data.get("crs"),
            bounds=data.get("bounds"),
            transform=data.get("transform"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class AnalysisResult:
    """Complete record of a scientific analysis computation."""
    # Identity
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""
    image_id: str = ""
    
    # Analysis identification
    analysis_type: AnalysisType = AnalysisType.CUSTOM
    index_type: str = ""  # e.g., "NDVI", "NDWI", "MNDWI"
    status: AnalysisStatus = AnalysisStatus.PENDING
    
    # Input provenance
    source_band_mapping: List[BandMapping] = field(default_factory=list)
    parameters: AnalysisParameters = field(default_factory=AnalysisParameters)
    
    # Computation results
    statistics: AnalysisStatistics = field(default_factory=AnalysisStatistics)
    artifacts: List[AnalysisArtifact] = field(default_factory=list)
    
    # Processing metadata
    processing_time_ms: Optional[int] = None
    tool_version: str = "1.0.0"
    tool_name: str = ""
    
    # Error information
    error_message: Optional[str] = None
    error_details: Optional[str] = None
    
    # Timestamps
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    # VLM explanation linkage
    vlm_explanation_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for database storage."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "image_id": self.image_id,
            "analysis_type": self.analysis_type.value,
            "index_type": self.index_type,
            "status": self.status.value,
            "source_band_mapping": [bm.to_dict() for bm in self.source_band_mapping],
            "parameters": self.parameters.to_dict(),
            "statistics": self.statistics.to_dict(),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "processing_time_ms": self.processing_time_ms,
            "tool_version": self.tool_version,
            "tool_name": self.tool_name,
            "error_message": self.error_message,
            "error_details": self.error_details,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "vlm_explanation_id": self.vlm_explanation_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnalysisResult":
        """Create AnalysisResult from database record."""
        # Parse timestamps
        for ts_field in ["created_at", "started_at", "completed_at"]:
            if data.get(ts_field) and isinstance(data[ts_field], str):
                data[ts_field] = datetime.fromisoformat(data[ts_field].replace("Z", "+00:00"))
        
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            session_id=data.get("session_id", ""),
            image_id=data.get("image_id", ""),
            analysis_type=AnalysisType(data.get("analysis_type", "custom")),
            index_type=data.get("index_type", ""),
            status=AnalysisStatus(data.get("status", "pending")),
            source_band_mapping=[BandMapping.from_dict(bm) for bm in data.get("source_band_mapping", [])],
            parameters=AnalysisParameters.from_dict(data.get("parameters", {})),
            statistics=AnalysisStatistics.from_dict(data.get("statistics", {})),
            artifacts=[AnalysisArtifact.from_dict(a) for a in data.get("artifacts", [])],
            processing_time_ms=data.get("processing_time_ms"),
            tool_version=data.get("tool_version", "1.0.0"),
            tool_name=data.get("tool_name", ""),
            error_message=data.get("error_message"),
            error_details=data.get("error_details"),
            created_at=data.get("created_at", datetime.now(timezone.utc)),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            vlm_explanation_id=data.get("vlm_explanation_id"),
        )
    
    def mark_started(self):
        """Mark analysis as started."""
        self.status = AnalysisStatus.RUNNING
        self.started_at = datetime.now(timezone.utc)
    
    def mark_completed(self, processing_time_ms: int = None):
        """Mark analysis as completed."""
        self.status = AnalysisStatus.COMPLETED
        self.completed_at = datetime.now(timezone.utc)
        if processing_time_ms is not None:
            self.processing_time_ms = processing_time_ms
        elif self.started_at:
            self.processing_time_ms = int((self.completed_at - self.started_at).total_seconds() * 1000)
    
    def mark_failed(self, error_message: str, error_details: str = None):
        """Mark analysis as failed."""
        self.status = AnalysisStatus.FAILED
        self.completed_at = datetime.now(timezone.utc)
        self.error_message = error_message
        self.error_details = error_details
        if self.started_at:
            self.processing_time_ms = int((self.completed_at - self.started_at).total_seconds() * 1000)
    
    def is_successful(self) -> bool:
        """Check if analysis completed successfully."""
        return self.status == AnalysisStatus.COMPLETED and self.error_message is None
    
    def get_summary_for_vlm(self) -> str:
        """Get structured summary for VLM explanation."""
        if not self.is_successful():
            return f"Analysis failed: {self.error_message or 'Unknown error'}"
        
        stats = self.statistics
        summary = f"=== {self.index_type or self.analysis_type.value.upper()} Analysis Result ===\n"
        summary += f"Analysis ID: {self.id[:8]}...\n"
        summary += f"Tool: {self.tool_name} v{self.tool_version}\n"
        summary += f"Status: {self.status.value}\n"
        if self.completed_at:
            summary += f"Verified At: {self.completed_at.isoformat()}\n"
        
        if stats.valid_pixel_count > 0:
            summary += f"Valid pixels analyzed: {stats.valid_pixel_count:,} out of {stats.total_pixels:,} ({stats.coverage_percentage:.1f}% coverage)\n"
            
            if stats.mean is not None:
                summary += f"Mean {self.index_type}: {stats.mean:.4f}\n"
                summary += f"Range: {stats.min:.4f} to {stats.max:.4f}\n"
                summary += f"Std Dev: {stats.std:.4f}\n"
                if stats.median is not None:
                    summary += f"Median: {stats.median:.4f}\n"
                if stats.p25 is not None and stats.p75 is not None:
                    summary += f"Percentiles (25th/75th): {stats.p25:.4f} / {stats.p75:.4f}\n"
            
            # Classification breakdown based on index type
            if self.index_type == "NDVI":
                if stats.vegetation_percentage is not None:
                    summary += f"Vegetation (>0.3): {stats.vegetation_percentage:.1f}%\n"
                if stats.water_percentage is not None:
                    summary += f"Water (<0): {stats.water_percentage:.1f}%\n"
                if stats.bare_percentage is not None:
                    summary += f"Bare/Other: {stats.bare_percentage:.1f}%\n"
            elif self.index_type in ("NDWI", "MNDWI"):
                if stats.water_percentage is not None:
                    summary += f"Water (>0): {stats.water_percentage:.1f}%\n"
                if stats.vegetation_percentage is not None:
                    summary += f"Vegetation/Moist: {stats.vegetation_percentage:.1f}%\n"
                if stats.bare_percentage is not None:
                    summary += f"Bare/Other: {stats.bare_percentage:.1f}%\n"
            elif self.index_type == "EVI":
                if stats.vegetation_percentage is not None:
                    summary += f"Dense Vegetation (>0.4): {stats.vegetation_percentage:.1f}%\n"
                if stats.custom_classification:
                    if "sparse_vegetation_percentage" in stats.custom_classification:
                        summary += f"Sparse Vegetation (0.1-0.25): {stats.custom_classification['sparse_vegetation_percentage']:.1f}%\n"
                    if "non_vegetated_percentage" in stats.custom_classification:
                        summary += f"Non-Vegetated: {stats.custom_classification['non_vegetated_percentage']:.1f}%\n"
            elif self.index_type == "SAVI":
                if stats.vegetation_percentage is not None:
                    summary += f"Vegetation (>0.3): {stats.vegetation_percentage:.1f}%\n"
                if stats.bare_percentage is not None:
                    summary += f"Bare Soil (<=0.1): {stats.bare_percentage:.1f}%\n"
                if stats.custom_classification and "transitional_percentage" in stats.custom_classification:
                    summary += f"Transitional: {stats.custom_classification['transitional_percentage']:.1f}%\n"
            elif self.index_type == "VARI":
                if stats.vegetation_percentage is not None:
                    summary += f"Vegetation Proxy (>0.2): {stats.vegetation_percentage:.1f}%\n"
                if stats.custom_classification and "non_vegetated_percentage" in stats.custom_classification:
                    summary += f"Non-Vegetated Proxy: {stats.custom_classification['non_vegetated_percentage']:.1f}%\n"
            elif self.index_type == "NDBI":
                if stats.built_up_percentage is not None:
                    summary += f"Built-up (>0.1): {stats.built_up_percentage:.1f}%\n"
                if stats.custom_classification and "non_builtup_percentage" in stats.custom_classification:
                    summary += f"Non-Built-up: {stats.custom_classification['non_builtup_percentage']:.1f}%\n"
            elif self.index_type == "NDSI":
                if stats.snow_ice_percentage is not None:
                    summary += f"Snow/Ice (>0.4): {stats.snow_ice_percentage:.1f}%\n"
                if stats.custom_classification:
                    if "partial_snow_percentage" in stats.custom_classification:
                        summary += f"Partial Snow (0-0.4): {stats.custom_classification['partial_snow_percentage']:.1f}%\n"
                    if "no_snow_percentage" in stats.custom_classification:
                        summary += f"No Snow (<=0): {stats.custom_classification['no_snow_percentage']:.1f}%\n"
        
        # Band mapping provenance
        if self.source_band_mapping:
            summary += "\nBand Mapping (Provenance):\n"
            for bm in self.source_band_mapping:
                summary += f"  {bm.role}: Band {bm.band_index + 1} ({bm.band_name}) "
                if bm.wavelength_center_nm:
                    summary += f"[{bm.wavelength_center_nm:.0f}nm] "
                summary += f"[confidence: {bm.confidence:.1f}, source: {bm.source}]\n"
        
        # Processing info
        if self.processing_time_ms:
            summary += f"\nProcessing Time: {self.processing_time_ms} ms\n"
        
        summary += f"\n[VERIFIED SCIENTIFIC RESULT] This is a computed {self.index_type} result from actual raster data, not a visual estimate."
        summary += f"\nScientific Limitations: {self._get_scientific_limitations()}"
        return summary
    
    def _get_scientific_limitations(self) -> str:
        """Get scientific limitations for this analysis type."""
        limitations = {
            "NDVI": "NDVI saturates at high biomass (>0.7), is sensitive to soil background in sparse vegetation, and requires atmospheric correction for quantitative accuracy.",
            "NDWI": "NDWI can confuse water with built-up areas and shadows; MNDWI (using SWIR) is more robust for water detection.",
            "MNDWI": "MNDWI improves water detection but requires SWIR band; still affected by cloud shadows and dark surfaces.",
            "EVI": "EVI reduces atmospheric and soil effects but requires Blue band and sensor-specific coefficients (optimized for MODIS).",
            "SAVI": "SAVI minimizes soil brightness influence with factor L=0.5; optimal L varies with vegetation density (0 for dense, 1 for sparse).",
            "VARI": "VARI uses only visible bands as vegetation proxy; not a true biophysical index, cannot assess vegetation health or biomass.",
            "NDBI": "NDBI detects built-up areas but can confuse bare soil; best combined with NDBaI or other indices for urban mapping.",
            "NDSI": "NDSI maps snow/ice but can confuse clouds, salt flats, and bright soils; requires cloud masking for accuracy.",
        }
        return limitations.get(self.index_type, "Consult remote sensing literature for specific limitations of this index.")
    
    def get_visualization_artifact(self) -> Optional[AnalysisArtifact]:
        """Get the visualization artifact if available."""
        for artifact in self.artifacts:
            if artifact.artifact_type == "visualization":
                return artifact
        return None
    
    def get_raster_artifact(self) -> Optional[AnalysisArtifact]:
        """Get the raw raster artifact if available."""
        for artifact in self.artifacts:
            if artifact.artifact_type == "raster":
                return artifact
        return None