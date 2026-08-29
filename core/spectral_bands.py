"""Spectral band metadata model for remote sensing analysis."""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum


class SpectralRole(Enum):
    """Standard spectral band roles for remote sensing."""
    UNKNOWN = "unknown"
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    NIR = "nir"
    SWIR1 = "swir1"
    SWIR2 = "swir2"
    PANCHROMATIC = "panchromatic"
    CIRRUS = "cirrus"
    THERMAL = "thermal"
    COASTAL_AEROSOL = "coastal_aerosol"
    RED_EDGE1 = "red_edge1"
    RED_EDGE2 = "red_edge2"
    RED_EDGE3 = "red_edge3"
    WATER_VAPOR = "water_vapor"


@dataclass
class SpectralBandInfo:
    """Structured metadata for a single spectral band."""
    index: int
    name: str = "Unknown"
    dtype: str = "Unknown"
    description: Optional[str] = None
    
    # Spectral properties (optional - populated when available from source)
    wavelength_min_nm: Optional[float] = None
    wavelength_max_nm: Optional[float] = None
    wavelength_center_nm: Optional[float] = None
    bandwidth_nm: Optional[float] = None
    spectral_role: SpectralRole = SpectralRole.UNKNOWN
    role_confidence: float = 0.0  # 0.0 = unknown, 1.0 = confirmed from metadata
    
    # Source tracking
    role_source: str = "unknown"  # "metadata", "config", "inferred", "user"
    
    def __post_init__(self):
        if self.wavelength_min_nm is not None and self.wavelength_max_nm is not None:
            if self.wavelength_center_nm is None:
                self.wavelength_center_nm = (self.wavelength_min_nm + self.wavelength_max_nm) / 2
            if self.bandwidth_nm is None:
                self.bandwidth_nm = self.wavelength_max_nm - self.wavelength_min_nm
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "dtype": self.dtype,
            "description": self.description,
            "wavelength_min_nm": self.wavelength_min_nm,
            "wavelength_max_nm": self.wavelength_max_nm,
            "wavelength_center_nm": self.wavelength_center_nm,
            "bandwidth_nm": self.bandwidth_nm,
            "spectral_role": self.spectral_role.value,
            "role_confidence": self.role_confidence,
            "role_source": self.role_source,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpectralBandInfo":
        return cls(
            index=data.get("index", 0),
            name=data.get("name", "Unknown"),
            dtype=data.get("dtype", "Unknown"),
            description=data.get("description"),
            wavelength_min_nm=data.get("wavelength_min_nm"),
            wavelength_max_nm=data.get("wavelength_max_nm"),
            wavelength_center_nm=data.get("wavelength_center_nm"),
            bandwidth_nm=data.get("bandwidth_nm"),
            spectral_role=SpectralRole(data.get("spectral_role", "unknown")),
            role_confidence=data.get("role_confidence", 0.0),
            role_source=data.get("role_source", "unknown"),
        )


@dataclass
class DatasetSpectralProfile:
    """Complete spectral profile of a dataset."""
    bands: List[SpectralBandInfo] = field(default_factory=list)
    
    # Dataset-level properties
    sensor_name: Optional[str] = None
    platform: Optional[str] = None
    processing_level: Optional[str] = None
    
    @property
    def band_count(self) -> int:
        return len(self.bands)
    
    def get_band_by_role(self, role: SpectralRole) -> Optional[SpectralBandInfo]:
        """Get the band with the specified spectral role."""
        matches = [b for b in self.bands if b.spectral_role == role]
        if not matches:
            return None
        # Return highest confidence match
        return max(matches, key=lambda b: b.role_confidence)
    
    def get_band_index_by_role(self, role: SpectralRole) -> Optional[int]:
        """Get the 0-based index of the band with the specified role."""
        band = self.get_band_by_role(role)
        return band.index - 1 if band else None
    
    def has_role(self, role: SpectralRole, min_confidence: float = 0.5) -> bool:
        """Check if dataset has a band with the specified role at minimum confidence."""
        band = self.get_band_by_role(role)
        return band is not None and band.role_confidence >= min_confidence
    
    def can_compute_ndvi(self, min_confidence: float = 0.5) -> bool:
        """Check if dataset has required bands for NDVI (Red + NIR)."""
        return (self.has_role(SpectralRole.RED, min_confidence) and 
                self.has_role(SpectralRole.NIR, min_confidence))
    
    def can_compute_ndwi(self, min_confidence: float = 0.5) -> bool:
        """Check if dataset has required bands for NDWI (Green + NIR)."""
        return (self.has_role(SpectralRole.GREEN, min_confidence) and 
                self.has_role(SpectralRole.NIR, min_confidence))
    
    def can_compute_mndwi(self, min_confidence: float = 0.5) -> bool:
        """Check if dataset has required bands for MNDWI (Green + SWIR)."""
        return (self.has_role(SpectralRole.GREEN, min_confidence) and 
                self.has_role(SpectralRole.SWIR1, min_confidence))
    
    def get_missing_roles(self, required_roles: List[SpectralRole], 
                          min_confidence: float = 0.5) -> List[SpectralRole]:
        """Get list of required roles that are missing or below confidence."""
        return [role for role in required_roles if not self.has_role(role, min_confidence)]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "bands": [b.to_dict() for b in self.bands],
            "band_count": self.band_count,
            "sensor_name": self.sensor_name,
            "platform": self.platform,
            "processing_level": self.processing_level,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetSpectralProfile":
        profile = cls(
            bands=[SpectralBandInfo.from_dict(b) for b in data.get("bands", [])],
            sensor_name=data.get("sensor_name"),
            platform=data.get("platform"),
            processing_level=data.get("processing_level"),
        )
        return profile


# Known sensor band configurations (for inference when metadata is incomplete)
SENSOR_BAND_CONFIGS: Dict[str, Dict[int, Dict[str, Any]]] = {
    "landsat-8": {
        1: {"role": SpectralRole.COASTAL_AEROSOL, "center": 443, "width": 20},
        2: {"role": SpectralRole.BLUE, "center": 482, "width": 60},
        3: {"role": SpectralRole.GREEN, "center": 561, "width": 60},
        4: {"role": SpectralRole.RED, "center": 655, "width": 50},
        5: {"role": SpectralRole.NIR, "center": 865, "width": 40},
        6: {"role": SpectralRole.SWIR1, "center": 1610, "width": 80},
        7: {"role": SpectralRole.SWIR2, "center": 2200, "width": 180},
        8: {"role": SpectralRole.PANCHROMATIC, "center": 590, "width": 180},
        9: {"role": SpectralRole.CIRRUS, "center": 1375, "width": 30},
    },
    "landsat-9": {
        1: {"role": SpectralRole.COASTAL_AEROSOL, "center": 443, "width": 20},
        2: {"role": SpectralRole.BLUE, "center": 482, "width": 60},
        3: {"role": SpectralRole.GREEN, "center": 561, "width": 60},
        4: {"role": SpectralRole.RED, "center": 655, "width": 50},
        5: {"role": SpectralRole.NIR, "center": 865, "width": 40},
        6: {"role": SpectralRole.SWIR1, "center": 1610, "width": 80},
        7: {"role": SpectralRole.SWIR2, "center": 2200, "width": 180},
        8: {"role": SpectralRole.PANCHROMATIC, "center": 590, "width": 180},
        9: {"role": SpectralRole.CIRRUS, "center": 1375, "width": 30},
    },
    "sentinel-2": {
        1: {"role": SpectralRole.COASTAL_AEROSOL, "center": 443, "width": 20},
        2: {"role": SpectralRole.BLUE, "center": 490, "width": 65},
        3: {"role": SpectralRole.GREEN, "center": 560, "width": 35},
        4: {"role": SpectralRole.RED, "center": 665, "width": 30},
        5: {"role": SpectralRole.RED_EDGE1, "center": 705, "width": 15},
        6: {"role": SpectralRole.RED_EDGE2, "center": 740, "width": 15},
        7: {"role": SpectralRole.RED_EDGE3, "center": 783, "width": 20},
        8: {"role": SpectralRole.NIR, "center": 842, "width": 115},
        8: {"role": SpectralRole.NIR, "center": 865, "width": 20},  # Narrow NIR
        9: {"role": SpectralRole.WATER_VAPOR, "center": 945, "width": 20},
        10: {"role": SpectralRole.CIRRUS, "center": 1375, "width": 30},
        11: {"role": SpectralRole.SWIR1, "center": 1610, "width": 90},
        12: {"role": SpectralRole.SWIR2, "center": 2190, "width": 180},
    },
    "modis": {
        1: {"role": SpectralRole.RED, "center": 645, "width": 50},
        2: {"role": SpectralRole.NIR, "center": 858, "width": 35},
        3: {"role": SpectralRole.BLUE, "center": 469, "width": 20},
        4: {"role": SpectralRole.GREEN, "center": 555, "width": 35},
        5: {"role": SpectralRole.SWIR1, "center": 1240, "width": 50},
        6: {"role": SpectralRole.SWIR2, "center": 1640, "width": 50},
        7: {"role": SpectralRole.SWIR2, "center": 2130, "width": 50},
    },
}


def infer_spectral_roles_from_config(profile: DatasetSpectralProfile, 
                                      sensor_hint: Optional[str] = None) -> DatasetSpectralProfile:
    """
    Infer spectral roles from known sensor configurations when metadata is incomplete.
    Modifies profile in place and returns it.
    """
    if not sensor_hint:
        # Try to infer from tags or platform
        return profile
    
    sensor_hint = sensor_hint.lower()
    config = None
    for known_sensor, band_config in SENSOR_BAND_CONFIGS.items():
        if known_sensor in sensor_hint or sensor_hint in known_sensor:
            config = band_config
            break
    
    if not config:
        return profile
    
    for band in profile.bands:
        if band.spectral_role == SpectralRole.UNKNOWN and band.index in config:
            cfg = config[band.index]
            band.spectral_role = cfg["role"]
            band.wavelength_center_nm = cfg["center"]
            band.bandwidth_nm = cfg["width"]
            band.wavelength_min_nm = cfg["center"] - cfg["width"] / 2
            band.wavelength_max_nm = cfg["center"] + cfg["width"] / 2
            band.role_confidence = 0.7  # Inferred from sensor config
            band.role_source = f"inferred_from_{sensor_hint}"
    
    return profile


def build_spectral_profile_from_metadata(metadata: Dict[str, Any]) -> DatasetSpectralProfile:
    """
    Build a DatasetSpectralProfile from raw metadata dictionary.
    This is the main entry point for creating spectral profiles from parsed metadata.
    """
    profile = DatasetSpectralProfile()
    
    # Extract sensor/platform info
    tags = metadata.get("tags", {})
    if tags:
        profile.sensor_name = tags.get("SENSOR") or tags.get("sensor") or tags.get("SPACECRAFT_NAME")
        profile.platform = tags.get("PLATFORM") or tags.get("platform") or tags.get("SPACECRAFT_NAME")
        profile.processing_level = tags.get("PROCESSING_LEVEL") or tags.get("processing_level")
    
    bands_data = metadata.get("bands", [])
    if not bands_data:
        # Fallback: create basic bands from band_count
        band_count = metadata.get("band_count", 0)
        for i in range(1, band_count + 1):
            band = SpectralBandInfo(
                index=i,
                name=f"Band {i}",
                dtype=metadata.get("dtype", "Unknown"),
            )
            profile.bands.append(band)
        return profile
    
    for i, band_data in enumerate(bands_data):
        if isinstance(band_data, dict):
            band = SpectralBandInfo(
                index=band_data.get("index", i + 1),
                name=band_data.get("name", f"Band {i + 1}"),
                dtype=band_data.get("dtype", "Unknown"),
                description=band_data.get("description"),
            )
        else:
            band = SpectralBandInfo(
                index=i + 1,
                name=str(band_data),
                dtype="Unknown",
            )
        
        # Try to determine spectral role from name/description
        _infer_role_from_name(band)
        profile.bands.append(band)
    
    # Try to infer roles from sensor config if available
    sensor_hint = profile.sensor_name or profile.platform
    infer_spectral_roles_from_config(profile, sensor_hint)
    
    return profile


def _infer_role_from_name(band: SpectralBandInfo) -> None:
    """Infer spectral role from band name/description."""
    name = band.name.lower()
    desc = (band.description or "").lower()
    combined = f"{name} {desc}"
    
    # Direct name matches with high confidence - ordered to avoid substring conflicts
    # NIR must come before RED to avoid "red" matching in "near infrared"
    # Use word-boundary-aware matching for short aliases
    role_map = [
        (SpectralRole.NIR, ["nir", "near infrared", "near-ir", "band 4", "b4", "b04", "8a"]),
        (SpectralRole.SWIR1, ["swir1", "swir 1", "shortwave", "band 5", "b5", "b05", "11"]),
        (SpectralRole.SWIR2, ["swir2", "swir 2", "band 6", "b6", "b06", "12"]),
        (SpectralRole.RED, ["red", "r", "band 1", "b1", "b01"]),
        (SpectralRole.GREEN, ["green", "g", "band 2", "b2", "b02"]),
        (SpectralRole.BLUE, ["blue", "b", "band 3", "b3", "b03"]),
        (SpectralRole.PANCHROMATIC, ["pan", "panchromatic", "band 8", "b8", "b08"]),
        (SpectralRole.CIRRUS, ["cirrus", "band 9", "b9", "b09", "10"]),
        (SpectralRole.COASTAL_AEROSOL, ["coastal", "aerosol", "band 1", "b1", "b01"]),
        (SpectralRole.RED_EDGE1, ["red edge 1", "red-edge1", "band 5", "b5", "b05"]),
        (SpectralRole.RED_EDGE2, ["red edge 2", "red-edge2", "band 6", "b6", "b06"]),
        (SpectralRole.RED_EDGE3, ["red edge 3", "red-edge3", "band 7", "b7", "b07"]),
        (SpectralRole.WATER_VAPOR, ["water vapor", "water-vapor", "band 9", "b9", "b09"]),
    ]
    
    for role, aliases in role_map:
        if any(_alias_matches(alias, combined) for alias in aliases):
            band.spectral_role = role
            band.role_confidence = 0.8
            band.role_source = "metadata_name"
            return
    
    # If no match, leave as UNKNOWN with low confidence
    band.spectral_role = SpectralRole.UNKNOWN
    band.role_confidence = 0.0
    band.role_source = "unknown"


def _alias_matches(alias: str, text: str) -> bool:
    """
    Check if alias matches in text with word boundary awareness.
    For short aliases (<= 2 chars), require word boundaries.
    """
    if len(alias) <= 2:
        # Use word boundaries for short aliases
        import re
        pattern = r'\b' + re.escape(alias) + r'\b'
        return bool(re.search(pattern, text))
    else:
        # For longer aliases, simple substring match is fine
        return alias in text


def create_analysis_band_mapping(profile: DatasetSpectralProfile, 
                                  required_roles: List[SpectralRole],
                                  min_confidence: float = 0.5) -> Dict[str, Any]:
    """
    Create a band mapping for analysis tools.
    Returns mapping of role -> band index (0-based) and confidence info.
    """
    mapping = {}
    missing = []
    
    for role in required_roles:
        band = profile.get_band_by_role(role)
        if band and band.role_confidence >= min_confidence:
            mapping[role.value] = {
                "band_index": band.index - 1,
                "band_name": band.name,
                "confidence": band.role_confidence,
                "source": band.role_source,
                "wavelength_center_nm": band.wavelength_center_nm,
            }
        else:
            missing.append(role.value)
    
    return {
        "mapping": mapping,
        "missing_bands": missing,
        "can_proceed": len(missing) == 0,
        "confidence_threshold": min_confidence,
    }