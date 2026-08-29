"""Integration tests for Phase 2 scientific analysis tools with real raster data."""
import pytest
import numpy as np
from pathlib import Path

from core import MetadataParser, Orchestrator, create_vlm_engine
from core.spectral_bands import (
    DatasetSpectralProfile, 
    SpectralRole, 
    build_spectral_profile_from_metadata,
    create_analysis_band_mapping,
)
from tools import NDVITool, NDWITool
from core.analysis_result import AnalysisType, AnalysisParameters, AnalysisStatus


class TestNDVIWithRealData:
    """Test NDVI tool with real GeoTIFF data."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures."""
        cls.fixture_path = Path("tests/fixtures/test_ndvi.tif")
        assert cls.fixture_path.exists(), "Test fixture not found. Run create_test_geotiff.py first."
        
        cls.parser = MetadataParser()
        cls.metadata = cls.parser.parse(str(cls.fixture_path))
        # Use read_all_bands to get all 4 bands for scientific analysis
        cls.image_data, _ = cls.parser.read_all_bands(str(cls.fixture_path))
    
    def test_metadata_parsing(self):
        """Test that metadata is correctly parsed from GeoTIFF."""
        assert self.metadata["file_name"] == "test_ndvi.tif"
        assert self.metadata["format"] == "GeoTIFF"
        assert self.metadata["width"] == 100
        assert self.metadata["height"] == 100
        assert self.metadata["band_count"] == 4
        assert self.metadata["is_georeferenced"] is True
        assert self.metadata["crs"] == "EPSG:32633"
        
        # Check bands have descriptions
        bands = self.metadata["bands"]
        assert len(bands) == 4
        assert bands[0]["name"] == "Red"
        assert bands[1]["name"] == "Green"
        assert bands[2]["name"] == "Blue"
        assert bands[3]["name"] == "NIR"
    
    def test_spectral_profile_building(self):
        """Test building spectral profile from GeoTIFF metadata."""
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        assert profile.band_count == 4
        assert profile.sensor_name == "TEST"
        
        # Check spectral roles were inferred from descriptions
        red_band = profile.get_band_by_role(SpectralRole.RED)
        assert red_band is not None
        assert red_band.index == 1
        
        nir_band = profile.get_band_by_role(SpectralRole.NIR)
        assert nir_band is not None
        assert nir_band.index == 4
        
        # NDVI should be computable
        assert profile.can_compute_ndvi()
    
    def test_band_mapping_creation(self):
        """Test creating band mapping for NDVI."""
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        required = [SpectralRole.RED, SpectralRole.NIR]
        mapping = create_analysis_band_mapping(profile, required)
        
        assert mapping["can_proceed"] is True
        assert "red" in mapping["mapping"]
        assert "nir" in mapping["mapping"]
        assert mapping["mapping"]["red"]["band_index"] == 0
        assert mapping["mapping"]["nir"]["band_index"] == 3
        assert len(mapping["missing_bands"]) == 0
    
    def test_ndvi_tool_compute(self):
        """Test NDVI computation with real data."""
        tool = NDVITool()
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        # Validate bands
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        # Execute computation
        result_dict, computed_mapping = tool.execute(
            self.image_data, self.metadata, profile
        )
        
        # Check result structure
        assert "ndvi_data" in result_dict
        assert "ndvi_visualization" in result_dict
        assert "statistics" in result_dict
        
        ndvi_data = result_dict["ndvi_data"]
        assert ndvi_data.shape == (100, 100)
        assert ndvi_data.dtype == np.float32
        
        # Check statistics
        stats = result_dict["statistics"]
        assert stats["valid_pixel_count"] > 0
        assert stats["total_pixels"] == 10000
        assert stats["mean"] is not None
        
        # Vegetation patch should have high NDVI (>0.5)
        # Water patch should have negative NDVI
        # The tool computes overall statistics, not per-patch
        # But we can verify the range makes sense
        assert -1.0 <= stats["min"] <= 1.0
        assert -1.0 <= stats["max"] <= 1.0
        assert -1.0 <= stats["mean"] <= 1.0
    
    def test_ndvi_classification_percentages(self):
        """Test NDVI vegetation/water/bare classification."""
        tool = NDVITool()
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        result_dict, _ = tool.execute(self.image_data, self.metadata, profile)
        stats = result_dict["statistics"]
        
        # With our test data:
        # - Dense vegetation patch (20:40, 20:40): NDVI ~0.87
        # - Water patch (10:15, 10:15): NDVI ~-0.33
        # - Sparse veg (60:80, 60:80): NDVI ~0.17
        # - Soil background: NDVI ~-0.2
        
        # Should have some vegetation pixels (>0.3)
        assert stats.get("vegetation_percentage", 0) > 0
        
        # Should have some water pixels (<0)
        assert stats.get("water_percentage", 0) > 0
        
        # Should have bare/other
        assert stats.get("bare_percentage", 0) >= 0

    def test_ndvi_visualization(self):
        """Test NDVI visualization generation."""
        tool = NDVITool()
        profile = build_spectral_profile_from_metadata(self.metadata)
    
        result_dict, _ = tool.execute(self.image_data, self.metadata, profile)
    
        viz = result_dict["ndvi_visualization"]
        assert viz is not None
        assert viz.shape == (100, 100, 3)  # RGB
        assert viz.dtype == np.uint8
        
        # Check that visualization is not grayscale (has color variation)
        # Vegetation area (high NDVI) and water area (low NDVI) should have different colors
        veg_pixel = viz[30, 30]  # In vegetation patch (high NDVI)
        water_pixel = viz[12, 12]  # In water patch (negative NDVI)
        soil_pixel = viz[50, 50]  # In soil background (low NDVI)
        
        # At least one channel should differ between vegetation and water
        # (indicating color mapping is applied, not grayscale)
        veg_water_diff = np.abs(veg_pixel.astype(float) - water_pixel.astype(float)).sum()
        veg_soil_diff = np.abs(veg_pixel.astype(float) - soil_pixel.astype(float)).sum()
        
        assert veg_water_diff > 0, "Visualization should show color difference between vegetation and water"
        assert veg_soil_diff > 0, "Visualization should show color difference between vegetation and soil"


class TestNDVIWithRGBOnly:
    """Test NDVI tool correctly rejects RGB-only imagery."""
    
    @classmethod
    def setup_class(cls):
        cls.fixture_path = Path("tests/fixtures/test_rgb.tif")
        assert cls.fixture_path.exists()
        
        cls.parser = MetadataParser()
        cls.metadata = cls.parser.parse(str(cls.fixture_path))
        cls.image_data, _ = cls.parser.read_image_data(str(cls.fixture_path))
    
    def test_rgb_only_detection(self):
        """Test that RGB-only data is detected as insufficient for NDVI."""
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        # Should have 3 bands
        assert profile.band_count == 3
        
        # Should have Red, Green, Blue roles
        assert profile.has_role(SpectralRole.RED)
        assert profile.has_role(SpectralRole.GREEN)
        assert profile.has_role(SpectralRole.BLUE)
        
        # Should NOT have NIR
        assert not profile.has_role(SpectralRole.NIR)
        
        # NDVI should not be computable
        assert not profile.can_compute_ndvi()
    
    def test_tool_validation_fails(self):
        """Test that NDVI tool validation fails for RGB-only data."""
        tool = NDVITool()
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is False
        assert "nir" in validation["missing_bands"]
        
        # Execute should raise ValueError
        with pytest.raises(ValueError, match="Missing required bands"):
            tool.execute(self.image_data, self.metadata, profile)


class TestNDWIWithRealData:
    """Test NDWI tool with real GeoTIFF data."""
    
    @classmethod
    def setup_class(cls):
        cls.fixture_path = Path("tests/fixtures/test_ndwi.tif")
        assert cls.fixture_path.exists()
        
        cls.parser = MetadataParser()
        cls.metadata = cls.parser.parse(str(cls.fixture_path))
        # Use read_all_bands to get all 5 bands for scientific analysis
        cls.image_data, _ = cls.parser.read_all_bands(str(cls.fixture_path))
    
    def test_metadata_parsing(self):
        """Test metadata parsing for 5-band GeoTIFF."""
        assert self.metadata["band_count"] == 5
        bands = self.metadata["bands"]
        assert len(bands) == 5
        assert bands[3]["name"] == "NIR"
        assert bands[4]["name"] == "SWIR1"
    
    def test_ndwi_capability(self):
        """Test NDWI capability detection."""
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        # Should have Green and NIR
        assert profile.has_role(SpectralRole.GREEN)
        assert profile.has_role(SpectralRole.NIR)
        assert profile.has_role(SpectralRole.SWIR1)
        
        # NDWI and MNDWI should be computable
        assert profile.can_compute_ndwi()
        assert profile.can_compute_mndwi()
    
    def test_ndwi_tool_compute(self):
        """Test NDWI computation."""
        tool = NDWITool()
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, _ = tool.execute(self.image_data, self.metadata, profile)
        
        assert "ndwi_data" in result_dict
        assert "ndwi_visualization" in result_dict
        
        ndwi_data = result_dict["ndwi_data"]
        assert ndwi_data.shape == (100, 100)
        
        stats = result_dict["statistics"]
        assert stats["valid_pixel_count"] > 0
        
        # Water should have positive NDWI, vegetation negative
        assert stats.get("water_percentage", 0) >= 0
    
    def test_mndwi_compute(self):
        """Test MNDWI computation (Green - SWIR)."""
        tool = NDWITool()
        profile = build_spectral_profile_from_metadata(self.metadata)
        
        # Use MNDWI parameter
        params = AnalysisParameters(custom_params={"use_mndwi": True})
        result_dict, _ = tool.execute(self.image_data, self.metadata, profile, params)
        
        assert result_dict["metadata"]["analysis_type"] == "ndwi"
        # The index_type should be MNDWI
        # (Note: the tool returns index_type in metadata)
        stats = result_dict["statistics"]
        assert stats["valid_pixel_count"] > 0


class TestOrchestratorIntegration:
    """Test orchestrator intent classification and tool routing."""
    
    def test_vegetation_intent_ndvi(self):
        """Test vegetation intent maps to NDVI tool."""
        orchestrator = Orchestrator()
        
        # Use metadata with Red + NIR
        metadata = {
            "file_name": "test.tif",
            "width": 100,
            "height": 100,
            "band_count": 4,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint16", "description": "Red band"},
                {"index": 2, "name": "Green", "dtype": "uint16", "description": "Green band"},
                {"index": 3, "name": "Blue", "dtype": "uint16", "description": "Blue band"},
                {"index": 4, "name": "NIR", "dtype": "uint16", "description": "Near Infrared"},
            ],
            "format": "GeoTIFF",
            "is_georeferenced": True,
        }
        
        intent = orchestrator.classify_intent("Calculate NDVI", metadata)
        assert intent.type.value == "vegetation"
        assert intent.suggested_tool == "ndvi"
        assert "red" in intent.required_roles
        assert "nir" in intent.required_roles
        
        # Should be able to use tool
        can_use = orchestrator.check_spectral_availability(intent, metadata)
        assert can_use is True
    
    def test_water_intent_ndwi(self):
        """Test water intent maps to NDWI tool."""
        orchestrator = Orchestrator()
        
        metadata = {
            "file_name": "test.tif",
            "width": 100,
            "height": 100,
            "band_count": 4,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint16"},
                {"index": 2, "name": "Green", "dtype": "uint16"},
                {"index": 3, "name": "Blue", "dtype": "uint16"},
                {"index": 4, "name": "NIR", "dtype": "uint16"},
            ],
            "format": "GeoTIFF",
        }
        
        intent = orchestrator.classify_intent("Detect water bodies", metadata)
        assert intent.type.value == "water"
        assert intent.suggested_tool == "ndwi"
        
        can_use = orchestrator.check_spectral_availability(intent, metadata)
        assert can_use is True
    
    def test_rgb_only_no_tool(self):
        """Test RGB-only image cannot use NDVI tool."""
        orchestrator = Orchestrator()
        
        metadata = {
            "file_name": "test.jpg",
            "width": 100,
            "height": 100,
            "band_count": 3,
            "bands": ["R", "G", "B"],
            "format": "JPEG",
        }
        
        intent = orchestrator.classify_intent("Calculate NDVI", metadata)
        assert intent.type.value == "vegetation"
        assert intent.suggested_tool == "ndvi"
        
        # But spectral availability should fail
        can_use = orchestrator.check_spectral_availability(intent, metadata)
        assert can_use is False
        
        # Tool message should explain missing bands
        msg = orchestrator.get_tool_message(intent, metadata)
        assert "NIR" in msg
        assert "Cannot compute NDVI" in msg


class TestAnalysisResultPersistence:
    """Test analysis result data model serialization."""
    
    def test_ndvi_result_serialization(self):
        """Test NDVI AnalysisResult round-trip serialization."""
        from core.analysis_result import (
            AnalysisResult, AnalysisStatus, AnalysisType, 
            BandMapping, AnalysisStatistics, AnalysisArtifact
        )
        
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
            index_type="NDVI",
            status=AnalysisStatus.COMPLETED,
            tool_name="ndvi",
            tool_version="1.0.0",
        )
        
        result.mark_completed(processing_time_ms=1250)
        
        result.statistics = AnalysisStatistics(
            mean=0.42,
            min=-0.25,
            max=0.85,
            std=0.18,
            valid_pixel_count=9500,
            total_pixels=10000,
            coverage_percentage=95.0,
            vegetation_percentage=55.0,
            water_percentage=5.0,
            bare_percentage=40.0,
        )
        
        result.source_band_mapping = [
            BandMapping(role="red", band_index=0, band_name="Red", confidence=0.9, source="metadata"),
            BandMapping(role="nir", band_index=3, band_name="NIR", confidence=0.9, source="metadata"),
        ]
        
        result.artifacts = [
            AnalysisArtifact(
                storage_path="session/img/analysis/ndvi/raster_abc123.tif",
                artifact_type="raster",
                format="geotiff",
                description="NDVI computation result",
                size_bytes=40960,
                width=100,
                height=100,
            ),
            AnalysisArtifact(
                storage_path="session/img/analysis/ndvi/visualization_def456.png",
                artifact_type="visualization",
                format="png",
                description="NDVI visualization",
                size_bytes=15360,
                width=100,
                height=100,
            ),
        ]
        
        # Serialize
        data = result.to_dict()
        
        assert data["session_id"] == "test-session"
        assert data["analysis_type"] == "ndvi"
        assert data["status"] == "completed"
        assert len(data["source_band_mapping"]) == 2
        assert len(data["artifacts"]) == 2
        assert data["statistics"]["vegetation_percentage"] == 55.0
        
        # Deserialize
        result2 = AnalysisResult.from_dict(data)
        
        assert result2.session_id == "test-session"
        assert result2.analysis_type == AnalysisType.NDVI
        assert result2.status == AnalysisStatus.COMPLETED
        assert result2.is_successful()
        assert len(result2.source_band_mapping) == 2
        assert len(result2.artifacts) == 2
        assert result2.statistics.vegetation_percentage == 55.0
    
    def test_failed_result_serialization(self):
        """Test failed AnalysisResult serialization."""
        from core.analysis_result import (
            AnalysisResult, AnalysisStatus, AnalysisType
        )
        
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        result.mark_failed("Missing NIR band", "Band mapping confidence threshold: 0.5")
        
        assert not result.is_successful()
        assert result.status == AnalysisStatus.FAILED
        assert result.error_message == "Missing NIR band"
        assert "Band mapping confidence" in result.error_details
        
        data = result.to_dict()
        assert data["status"] == "failed"
        assert data["error_message"] == "Missing NIR band"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])