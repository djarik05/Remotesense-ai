"""Tests for Phase 2 architectural foundation components."""
import pytest
import numpy as np
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

from core.spectral_bands import (
    SpectralBandInfo,
    DatasetSpectralProfile,
    SpectralRole,
    build_spectral_profile_from_metadata,
    create_analysis_band_mapping,
    infer_spectral_roles_from_config,
    SENSOR_BAND_CONFIGS,
)
from core.analysis_result import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
    BandMapping,
    AnalysisParameters,
    AnalysisStatistics,
    AnalysisArtifact,
)


class TestSpectralBandModels:
    """Tests for spectral band metadata models."""
    
    def test_spectral_band_info_creation(self):
        """Test creating a SpectralBandInfo."""
        band = SpectralBandInfo(
            index=1,
            name="Red",
            dtype="uint16",
            description="Red band",
            wavelength_min_nm=620.0,
            wavelength_max_nm=670.0,
            spectral_role=SpectralRole.RED,
            role_confidence=0.9,
            role_source="metadata",
        )
        
        assert band.index == 1
        assert band.name == "Red"
        assert band.spectral_role == SpectralRole.RED
        assert band.role_confidence == 0.9
        assert band.wavelength_center_nm == 645.0
        assert band.bandwidth_nm == 50.0
    
    def test_spectral_band_info_auto_calc(self):
        """Test auto-calculation of center and bandwidth."""
        band = SpectralBandInfo(
            index=4,
            name="NIR",
            wavelength_min_nm=845.0,
            wavelength_max_nm=885.0,
        )
        
        assert band.wavelength_center_nm == 865.0
        assert band.bandwidth_nm == 40.0
    
    def test_spectral_band_info_to_dict(self):
        """Test serialization to dict."""
        band = SpectralBandInfo(
            index=1,
            name="Red",
            spectral_role=SpectralRole.RED,
            role_confidence=0.8,
            role_source="metadata",
        )
        
        d = band.to_dict()
        assert d["index"] == 1
        assert d["spectral_role"] == "red"
        assert d["role_confidence"] == 0.8
    
    def test_spectral_band_info_from_dict(self):
        """Test deserialization from dict."""
        data = {
            "index": 4,
            "name": "NIR",
            "dtype": "uint16",
            "spectral_role": "nir",
            "role_confidence": 0.9,
            "role_source": "config",
        }
        
        band = SpectralBandInfo.from_dict(data)
        assert band.index == 4
        assert band.spectral_role == SpectralRole.NIR
        assert band.role_confidence == 0.9
    
    def test_dataset_spectral_profile(self):
        """Test DatasetSpectralProfile creation and queries."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=2, name="Green", spectral_role=SpectralRole.GREEN, role_confidence=0.9),
            SpectralBandInfo(index=3, name="Blue", spectral_role=SpectralRole.BLUE, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.9),
        ]
        
        profile = DatasetSpectralProfile(bands=bands, sensor_name="landsat-8")
        
        assert profile.band_count == 4
        assert profile.sensor_name == "landsat-8"
    
    def test_get_band_by_role(self):
        """Test getting band by spectral role."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.9),
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        red_band = profile.get_band_by_role(SpectralRole.RED)
        assert red_band is not None
        assert red_band.index == 1
        
        nir_band = profile.get_band_by_role(SpectralRole.NIR)
        assert nir_band is not None
        assert nir_band.index == 4
        
        swir_band = profile.get_band_by_role(SpectralRole.SWIR1)
        assert swir_band is None
    
    def test_has_role(self):
        """Test checking if role is available."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.9),
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        assert profile.has_role(SpectralRole.RED)
        assert profile.has_role(SpectralRole.NIR)
        assert not profile.has_role(SpectralRole.SWIR1)
        # Test confidence threshold
        assert profile.has_role(SpectralRole.RED, min_confidence=0.5)
        assert not profile.has_role(SpectralRole.RED, min_confidence=1.0)
    
    def test_can_compute_ndvi(self):
        """Test NDVI capability check."""
        # Has Red + NIR
        bands_ndvi = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.9),
        ]
        profile_ndvi = DatasetSpectralProfile(bands=bands_ndvi)
        assert profile_ndvi.can_compute_ndvi()
        
        # Missing NIR
        bands_no_nir = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=2, name="Green", spectral_role=SpectralRole.GREEN, role_confidence=0.9),
        ]
        profile_no_nir = DatasetSpectralProfile(bands=bands_no_nir)
        assert not profile_no_nir.can_compute_ndvi()
    
    def test_can_compute_ndwi(self):
        """Test NDWI capability check."""
        # Has Green + NIR
        bands_ndwi = [
            SpectralBandInfo(index=2, name="Green", spectral_role=SpectralRole.GREEN, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.9),
        ]
        profile_ndwi = DatasetSpectralProfile(bands=bands_ndwi)
        assert profile_ndwi.can_compute_ndwi()
    
    def test_get_missing_roles(self):
        """Test getting missing required roles."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        required = [SpectralRole.RED, SpectralRole.NIR, SpectralRole.GREEN]
        missing = profile.get_missing_roles(required)
        
        assert SpectralRole.NIR in missing
        assert SpectralRole.GREEN in missing
        assert SpectralRole.RED not in missing


class TestBuildSpectralProfile:
    """Tests for building spectral profiles from metadata."""
    
    def test_build_from_geotiff_metadata(self):
        """Test building profile from GeoTIFF-like metadata."""
        metadata = {
            "file_name": "test.tif",
            "band_count": 4,
            "dtype": "uint16",
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint16", "description": "Red band"},
                {"index": 2, "name": "Green", "dtype": "uint16", "description": "Green band"},
                {"index": 3, "name": "Blue", "dtype": "uint16", "description": "Blue band"},
                {"index": 4, "name": "NIR", "dtype": "uint16", "description": "Near Infrared"},
            ],
            "tags": {"SENSOR": "landsat-8"},
        }
        
        profile = build_spectral_profile_from_metadata(metadata)
        
        assert profile.band_count == 4
        assert profile.sensor_name == "landsat-8"
        
        # Check roles were inferred
        red = profile.get_band_by_role(SpectralRole.RED)
        assert red is not None
        assert red.index == 1
        
        nir = profile.get_band_by_role(SpectralRole.NIR)
        assert nir is not None
        assert nir.index == 4
    
    def test_build_from_rgb_metadata(self):
        """Test building profile from RGB-only metadata."""
        metadata = {
            "file_name": "test.jpg",
            "band_count": 3,
            "dtype": "uint8",
            "bands": [
                {"index": 1, "name": "R", "dtype": "uint8"},
                {"index": 2, "name": "G", "dtype": "uint8"},
                {"index": 3, "name": "B", "dtype": "uint8"},
            ],
        }
        
        profile = build_spectral_profile_from_metadata(metadata)
        
        assert profile.band_count == 3
        # RGB bands should be identified
        red = profile.get_band_by_role(SpectralRole.RED)
        green = profile.get_band_by_role(SpectralRole.GREEN)
        blue = profile.get_band_by_role(SpectralRole.BLUE)
        
        assert red is not None
        assert green is not None
        assert blue is not None
        # NIR should not be available
        assert not profile.has_role(SpectralRole.NIR)


class TestCreateAnalysisBandMapping:
    """Tests for analysis band mapping creation."""
    
    def test_mapping_with_available_bands(self):
        """Test creating band mapping when all required bands available."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=2, name="Green", spectral_role=SpectralRole.GREEN, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.9),
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        required = [SpectralRole.RED, SpectralRole.NIR]
        result = create_analysis_band_mapping(profile, required)
        
        assert result["can_proceed"] is True
        assert "red" in result["mapping"]
        assert "nir" in result["mapping"]
        assert result["mapping"]["red"]["band_index"] == 0
        assert result["mapping"]["nir"]["band_index"] == 3
        assert len(result["missing_bands"]) == 0
    
    def test_mapping_with_missing_bands(self):
        """Test creating band mapping when some bands missing."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=2, name="Green", spectral_role=SpectralRole.GREEN, role_confidence=0.9),
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        required = [SpectralRole.RED, SpectralRole.NIR]
        result = create_analysis_band_mapping(profile, required)
        
        assert result["can_proceed"] is False
        assert "red" in result["mapping"]
        assert "nir" not in result["mapping"]
        assert "nir" in result["missing_bands"]
    
    def test_mapping_confidence_threshold(self):
        """Test confidence threshold filtering."""
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.3),  # Low confidence
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        required = [SpectralRole.RED, SpectralRole.NIR]
        
        # With default threshold (0.5)
        result = create_analysis_band_mapping(profile, required)
        assert result["can_proceed"] is False
        assert "nir" in result["missing_bands"]
        
        # With low threshold
        result = create_analysis_band_mapping(profile, required, min_confidence=0.1)
        assert result["can_proceed"] is True


class TestInferSpectralRoles:
    """Tests for inferring spectral roles from sensor config."""
    
    def test_infer_landsat8(self):
        """Test inferring roles for Landsat 8."""
        bands = [
            SpectralBandInfo(index=i, name=f"Band {i}", dtype="uint16")
            for i in range(1, 10)
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        infer_spectral_roles_from_config(profile, "landsat-8")
        
        # Check key bands got roles
        assert profile.get_band_by_role(SpectralRole.RED).index == 4
        assert profile.get_band_by_role(SpectralRole.NIR).index == 5
        assert profile.get_band_by_role(SpectralRole.GREEN).index == 3
        assert profile.get_band_by_role(SpectralRole.BLUE).index == 2
    
    def test_infer_sentinel2(self):
        """Test inferring roles for Sentinel-2."""
        bands = [
            SpectralBandInfo(index=i, name=f"Band {i}", dtype="uint16")
            for i in range(1, 13)
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        infer_spectral_roles_from_config(profile, "sentinel-2")
        
        # Check key bands got roles
        assert profile.get_band_by_role(SpectralRole.RED).index == 4
        assert profile.get_band_by_role(SpectralRole.NIR).index == 8


class TestAnalysisResultModels:
    """Tests for analysis result data models."""
    
    def test_analysis_result_creation(self):
        """Test creating an AnalysisResult."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
            index_type="NDVI",
            status=AnalysisStatus.COMPLETED,
            tool_name="ndvi",
            tool_version="1.0.0",
        )
        
        assert result.session_id == "test-session"
        assert result.analysis_type == AnalysisType.NDVI
        assert result.status == AnalysisStatus.COMPLETED
        assert result.id is not None
    
    def test_analysis_result_mark_started(self):
        """Test marking analysis as started."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        result.mark_started()
        
        assert result.status == AnalysisStatus.RUNNING
        assert result.started_at is not None
    
    def test_analysis_result_mark_completed(self):
        """Test marking analysis as completed."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        result.mark_started()
        result.mark_completed(processing_time_ms=1500)
        
        assert result.status == AnalysisStatus.COMPLETED
        assert result.completed_at is not None
        assert result.processing_time_ms == 1500
    
    def test_analysis_result_mark_failed(self):
        """Test marking analysis as failed."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        result.mark_started()
        result.mark_failed("Missing NIR band", "Band mapping failed")
        
        assert result.status == AnalysisStatus.FAILED
        assert result.error_message == "Missing NIR band"
        assert result.error_details == "Band mapping failed"
    
    def test_is_successful(self):
        """Test checking if analysis was successful."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        assert not result.is_successful()  # PENDING
        
        result.mark_completed()
        assert result.is_successful()
        
        result.mark_failed("Error")
        assert not result.is_successful()
    
    def test_get_summary_for_vlm(self):
        """Test generating VLM summary."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
            index_type="NDVI",
            tool_name="ndvi",
            tool_version="1.0.0",
        )
        
        result.mark_completed()
        result.statistics = AnalysisStatistics(
            mean=0.45,
            min=-0.2,
            max=0.8,
            std=0.15,
            valid_pixel_count=10000,
            total_pixels=10240,
            coverage_percentage=97.6,
            vegetation_percentage=65.0,
            water_percentage=5.0,
            bare_percentage=30.0,
        )
        
        result.source_band_mapping = [
            BandMapping(role="red", band_index=0, band_name="Red", confidence=0.9, source="metadata"),
            BandMapping(role="nir", band_index=3, band_name="NIR", confidence=0.9, source="metadata"),
        ]
        
        summary = result.get_summary_for_vlm()
        
        assert "NDVI Analysis Result" in summary
        assert "ndvi v1.0.0" in summary
        assert "0.4500" in summary
        assert "65.0%" in summary
        assert "Band 1 (Red)" in summary
        assert "Band 4 (NIR)" in summary
        assert "actual raster data" in summary
    
    def test_analysis_result_to_dict(self):
        """Test serialization to dict."""
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
            index_type="NDVI",
            status=AnalysisStatus.COMPLETED,
        )
        
        d = result.to_dict()
        
        assert d["session_id"] == "test-session"
        assert d["analysis_type"] == "ndvi"
        assert d["status"] == "completed"
        assert "created_at" in d
    
    def test_analysis_result_from_dict(self):
        """Test deserialization from dict."""
        data = {
            "id": "test-id",
            "session_id": "test-session",
            "image_id": "test-image",
            "analysis_type": "ndvi",
            "index_type": "NDVI",
            "status": "completed",
            "source_band_mapping": [],
            "parameters": {},
            "statistics": {},
            "artifacts": [],
            "created_at": "2024-01-01T00:00:00",
        }
        
        result = AnalysisResult.from_dict(data)
        
        assert result.id == "test-id"
        assert result.session_id == "test-session"
        assert result.analysis_type == AnalysisType.NDVI
        assert result.status == AnalysisStatus.COMPLETED


class TestAnalysisParameters:
    """Tests for analysis parameters."""
    
    def test_default_parameters(self):
        """Test default parameter values."""
        params = AnalysisParameters()
        
        assert params.nodata_handling == "ignore"
        assert params.use_mndwi is False
        assert params.soil_adjustment_factor == 0.5
    
    def test_custom_parameters(self):
        """Test custom parameters."""
        params = AnalysisParameters(
            nodata_handling="mask",
            use_mndwi=True,
            custom_params={"custom_key": "custom_value"},
        )
        
        assert params.nodata_handling == "mask"
        assert params.use_mndwi is True
        assert params.custom_params["custom_key"] == "custom_value"
    
    def test_to_from_dict(self):
        """Test round-trip serialization."""
        params = AnalysisParameters(
            nodata_handling="interpolate",
            clip_range=[0.0, 1.0],
            custom_params={"test": "value"},
        )
        
        d = params.to_dict()
        params2 = AnalysisParameters.from_dict(d)
        
        assert params2.nodata_handling == "interpolate"
        assert params2.clip_range == [0.0, 1.0]
        assert params2.custom_params["test"] == "value"


class TestAnalysisStatistics:
    """Tests for analysis statistics."""
    
    def test_statistics_creation(self):
        """Test creating statistics."""
        stats = AnalysisStatistics(
            mean=0.5,
            std=0.1,
            min=0.0,
            max=1.0,
            valid_pixel_count=1000,
            total_pixels=1024,
        )
        
        assert stats.mean == 0.5
        assert stats.valid_pixel_count == 1000
    
    def test_to_dict_includes_classifications(self):
        """Test that classification percentages are included."""
        stats = AnalysisStatistics(
            vegetation_percentage=65.0,
            water_percentage=10.0,
            bare_percentage=25.0,
        )
        
        d = stats.to_dict()
        
        assert d["vegetation_percentage"] == 65.0
        assert d["water_percentage"] == 10.0
        assert d["bare_percentage"] == 25.0


class TestBandMapping:
    """Tests for band mapping model."""
    
    def test_band_mapping_creation(self):
        """Test creating band mapping."""
        bm = BandMapping(
            role="red",
            band_index=0,
            band_name="Red",
            wavelength_center_nm=655.0,
            confidence=0.9,
            source="metadata",
        )
        
        assert bm.role == "red"
        assert bm.band_index == 0
        assert bm.confidence == 0.9
    
    def test_to_from_dict(self):
        """Test round-trip serialization."""
        bm = BandMapping(
            role="nir",
            band_index=3,
            band_name="NIR",
            confidence=0.8,
            source="inferred",
        )
        
        d = bm.to_dict()
        bm2 = BandMapping.from_dict(d)
        
        assert bm2.role == "nir"
        assert bm2.band_index == 3
        assert bm2.confidence == 0.8


class TestAnalysisArtifact:
    """Tests for analysis artifact model."""
    
    def test_artifact_creation(self):
        """Test creating artifact."""
        artifact = AnalysisArtifact(
            storage_path="session/image/analysis/ndvi/raster_abc123.tif",
            artifact_type="raster",
            format="geotiff",
            description="NDVI computation result",
            size_bytes=1024000,
            width=512,
            height=512,
        )
        
        assert artifact.artifact_type == "raster"
        assert artifact.format == "geotiff"
        assert artifact.size_bytes == 1024000
    
    def test_to_from_dict(self):
        """Test round-trip serialization."""
        artifact = AnalysisArtifact(
            storage_path="test/path.tif",
            artifact_type="visualization",
            format="png",
            description="Test viz",
        )
        
        d = artifact.to_dict()
        artifact2 = AnalysisArtifact.from_dict(d)
        
        assert artifact2.storage_path == "test/path.tif"
        assert artifact2.artifact_type == "visualization"
        assert artifact2.format == "png"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])