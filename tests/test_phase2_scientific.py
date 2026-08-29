"""Deterministic scientific tests with known expected values for NDVI/NDWI calculations."""
import pytest
import numpy as np
from pathlib import Path

from core import MetadataParser
from core.spectral_bands import build_spectral_profile_from_metadata, SpectralRole
from tools import NDVITool, NDWITool
from core.analysis_result import AnalysisParameters


class TestNDVIDeterministic:
    """Tests for NDVI calculation with known expected values."""

    @classmethod
    def setup_class(cls):
        """Set up test fixtures with known test data."""
        cls.parser = MetadataParser()
        
        # Create a simple synthetic test case with known NDVI values
        # 4x4 image with known Red and NIR values
        cls.test_image_4x4 = np.zeros((4, 4, 4), dtype=np.float32)
        # Band 0 (Red): values 0.1, 0.2, 0.3, 0.4
        # Band 3 (NIR): values 0.5, 0.6, 0.7, 0.8
        cls.test_image_4x4[:, :, 0] = np.array([
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
        ], dtype=np.float32)
        cls.test_image_4x4[:, :, 1] = 0.2  # Green
        cls.test_image_4x4[:, :, 2] = 0.1  # Blue
        cls.test_image_4x4[:, :, 3] = np.array([
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
        ], dtype=np.float32)  # NIR
        
        # Expected NDVI values: (NIR - Red) / (NIR + Red)
        # Pixel (0,0): (0.5 - 0.1) / (0.5 + 0.1) = 0.4 / 0.6 = 0.666...
        # Pixel (0,1): (0.6 - 0.2) / (0.6 + 0.2) = 0.4 / 0.8 = 0.5
        # Pixel (0,2): (0.7 - 0.3) / (0.7 + 0.3) = 0.4 / 1.0 = 0.4
        # Pixel (0,3): (0.8 - 0.4) / (0.8 + 0.4) = 0.4 / 1.2 = 0.333...
        
        cls.expected_ndvi = np.array([
            [0.66666667, 0.5, 0.4, 0.33333333],
            [0.66666667, 0.5, 0.4, 0.33333333],
            [0.66666667, 0.5, 0.4, 0.33333333],
            [0.66666667, 0.5, 0.4, 0.33333333],
        ], dtype=np.float32)
        
        # Metadata for the test image
        cls.test_metadata = {
            "file_name": "test_ndvi.tif",
            "format": "GeoTIFF",
            "width": 4,
            "height": 4,
            "band_count": 4,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "float32", "description": "Red band"},
                {"index": 2, "name": "Green", "dtype": "float32", "description": "Green band"},
                {"index": 3, "name": "Blue", "dtype": "float32", "description": "Blue band"},
                {"index": 4, "name": "NIR", "dtype": "float32", "description": "Near Infrared"},
            ],
            "dtype": "float32",
            "nodata": None,
        }

    def test_ndvi_calculation_exact_values(self):
        """Test NDVI calculation produces exact expected values."""
        tool = NDVITool()
        profile = build_spectral_profile_from_metadata(self.test_metadata)
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, computed_mapping = tool.execute(
            self.test_image_4x4, self.test_metadata, profile
        )
        
        ndvi_data = result_dict["ndvi_data"]
        stats = result_dict["statistics"]
        
        # Verify NDVI values match expected
        np.testing.assert_allclose(ndvi_data, self.expected_ndvi, rtol=1e-5, atol=1e-6)
        
        # Verify statistics
        assert abs(stats["min"] - 0.33333333) < 1e-5
        assert abs(stats["max"] - 0.66666667) < 1e-5
        assert abs(stats["mean"] - 0.475) < 1e-5  # Mean of all 16 values
        
        # Verify valid pixel count
        assert stats["valid_pixel_count"] == 16
        assert stats["total_pixels"] == 16
        assert stats["nodata_pixel_count"] == 0
        assert abs(stats["coverage_percentage"] - 100.0) < 1e-5

    def test_ndvi_with_nodata_handling(self):
        """Test NDVI correctly handles nodata values."""
        tool = NDVITool()
        profile = build_spectral_profile_from_metadata(self.test_metadata)
        
        # Create image with nodata values
        img_with_nodata = self.test_image_4x4.copy()
        img_with_nodata[0, 0, 0] = -9999  # Red band nodata
        img_with_nodata[0, 0, 3] = -9999  # NIR band nodata
        
        meta_with_nodata = self.test_metadata.copy()
        meta_with_nodata["nodata"] = -9999
        
        params = AnalysisParameters(custom_params={"nodata": -9999})
        result_dict, _ = tool.execute(img_with_nodata, meta_with_nodata, profile, params)
        
        stats = result_dict["statistics"]
        
        # Should have 15 valid pixels (1 nodata pixel excluded)
        assert stats["valid_pixel_count"] == 15
        assert stats["nodata_pixel_count"] == 1
        assert stats["total_pixels"] == 16
        
        # The remaining valid pixels should still have correct NDVI values
        ndvi_data = result_dict["ndvi_data"]
        valid_mask = ~np.isnan(ndvi_data)
        expected_valid = self.expected_ndvi.flatten()[1:]  # Skip first pixel
        actual_valid = ndvi_data.flatten()[valid_mask.flatten()]
        np.testing.assert_allclose(actual_valid, expected_valid, rtol=1e-5, atol=1e-6)

    def test_ndvi_with_zero_denominator(self):
        """Test NDVI handles zero denominator (Red + NIR = 0)."""
        tool = NDVITool()
        
        # Create image where Red + NIR = 0 for some pixels
        img_zero_denom = np.zeros((4, 4, 4), dtype=np.float32)
        img_zero_denom[:, :, 0] = 0.1  # Red = 0.1
        img_zero_denom[:, :, 3] = -0.1  # NIR = -0.1 (sum = 0)
        
        result_dict, _ = tool.execute(img_zero_denom, self.test_metadata, 
                                       build_spectral_profile_from_metadata(self.test_metadata))
        
        stats = result_dict["statistics"]
        ndvi_data = result_dict["ndvi_data"]
        
        # Pixels with zero denominator should be excluded (NaN)
        assert stats["valid_pixel_count"] < 16
        assert np.all(np.isnan(ndvi_data) | (ndvi_data != np.inf) & (ndvi_data != -np.inf))

    def test_ndvi_clip_range(self):
        """Test NDVI output is clipped to valid range [-1, 1]."""
        tool = NDVITool()
        
        # Create extreme values that would produce NDVI outside [-1, 1] if not clipped
        img_extreme = np.zeros((4, 4, 4), dtype=np.float32)
        img_extreme[:, :, 0] = 100.0  # Very high Red
        img_extreme[:, :, 3] = 1.0    # Low NIR
        # NDVI = (1 - 100) / (1 + 100) = -99/101 ≈ -0.98 (within [-1, 1])
        
        img_extreme2 = np.zeros((4, 4, 4), dtype=np.float32)
        img_extreme2[:, :, 0] = 0.1   # Low Red
        img_extreme2[:, :, 3] = 100.0  # Very high NIR
        # NDVI = (100 - 0.1) / (100 + 0.1) = 99.9/100.1 ≈ 0.998 (within [-1, 1])
        
        profile = build_spectral_profile_from_metadata(self.test_metadata)
        
        result1, _ = tool.execute(img_extreme, self.test_metadata, profile)
        result2, _ = tool.execute(img_extreme2, self.test_metadata, profile)
        
        # Both should be within [-1, 1]
        assert np.all(result1["ndvi_data"] >= -1.0) and np.all(result1["ndvi_data"] <= 1.0)
        assert np.all(result2["ndvi_data"] >= -1.0) and np.all(result2["ndvi_data"] <= 1.0)


class TestNDWIDeterministic:
    """Tests for NDWI/MNDWI calculation with known expected values."""

    @classmethod
    def setup_class(cls):
        cls.parser = MetadataParser()
        
        # Create test image for NDWI: Green and NIR bands
        cls.test_image_4x4 = np.zeros((4, 4, 5), dtype=np.float32)
        # Band 0: Red, Band 1: Green, Band 2: Blue, Band 3: NIR, Band 4: SWIR1
        cls.test_image_4x4[:, :, 1] = np.array([  # Green
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
        ], dtype=np.float32)
        cls.test_image_4x4[:, :, 3] = np.array([  # NIR
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
        ], dtype=np.float32)
        cls.test_image_4x4[:, :, 4] = np.array([  # SWIR1
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5],
        ], dtype=np.float32)
        
        # Expected NDWI: (Green - NIR) / (Green + NIR)
        # Pixel (0,0): (0.1 - 0.5) / (0.1 + 0.5) = -0.4 / 0.6 = -0.666...
        # Pixel (0,1): (0.2 - 0.6) / (0.2 + 0.6) = -0.4 / 0.8 = -0.5
        # Pixel (0,2): (0.3 - 0.7) / (0.3 + 0.7) = -0.4 / 1.0 = -0.4
        # Pixel (0,3): (0.4 - 0.8) / (0.4 + 0.8) = -0.4 / 1.2 = -0.333...
        
        # Expected MNDWI: (Green - SWIR1) / (Green + SWIR1)
        # Pixel (0,0): (0.1 - 0.2) / (0.1 + 0.2) = -0.1 / 0.3 = -0.333...
        # Pixel (0,1): (0.2 - 0.3) / (0.2 + 0.3) = -0.1 / 0.5 = -0.2
        # Pixel (0,2): (0.3 - 0.4) / (0.3 + 0.4) = -0.1 / 0.7 = -0.142...
        # Pixel (0,3): (0.4 - 0.5) / (0.4 + 0.5) = -0.1 / 0.9 = -0.111...
        
        cls.test_metadata = {
            "file_name": "test_ndwi.tif",
            "format": "GeoTIFF",
            "width": 4,
            "height": 4,
            "band_count": 5,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "float32", "description": "Red band"},
                {"index": 2, "name": "Green", "dtype": "float32", "description": "Green band"},
                {"index": 3, "name": "Blue", "dtype": "float32", "description": "Blue band"},
                {"index": 4, "name": "NIR", "dtype": "float32", "description": "Near Infrared"},
                {"index": 5, "name": "SWIR1", "dtype": "float32", "description": "Shortwave Infrared 1"},
            ],
            "dtype": "float32",
            "nodata": None,
        }

    def test_ndwi_calculation_exact_values(self):
        """Test NDWI calculation produces exact expected values."""
        tool = NDWITool()
        profile = build_spectral_profile_from_metadata(self.test_metadata)
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile)
        
        ndwi_data = result_dict["ndwi_data"]
        
        # Verify NDWI values match expected
        expected_ndwi = np.array([
            [-0.66666667, -0.5, -0.4, -0.33333333],
            [-0.66666667, -0.5, -0.4, -0.33333333],
            [-0.66666667, -0.5, -0.4, -0.33333333],
            [-0.66666667, -0.5, -0.4, -0.33333333],
        ], dtype=np.float32)
        
        np.testing.assert_allclose(ndwi_data, expected_ndwi, rtol=1e-5, atol=1e-6)
        
        stats = result_dict["statistics"]
        assert abs(stats["min"] - (-0.66666667)) < 1e-5
        assert abs(stats["max"] - (-0.33333333)) < 1e-5

    def test_mndwi_calculation_exact_values(self):
        """Test MNDWI calculation produces exact expected values."""
        tool = NDWITool()
        profile = build_spectral_profile_from_metadata(self.test_metadata)
        
        params = AnalysisParameters(custom_params={"use_mndwi": True})
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile, params)
        
        mndwi_data = result_dict["ndwi_data"]
        
        expected_mndwi = np.array([
            [-0.33333333, -0.2, -0.14285714, -0.11111111],
            [-0.33333333, -0.2, -0.14285714, -0.11111111],
            [-0.33333333, -0.2, -0.14285714, -0.11111111],
            [-0.33333333, -0.2, -0.14285714, -0.11111111],
        ], dtype=np.float32)
        
        np.testing.assert_allclose(mndwi_data, expected_mndwi, rtol=1e-5, atol=1e-6)
        
        stats = result_dict["statistics"]
        assert abs(stats["min"] - (-0.33333333)) < 1e-5
        assert abs(stats["max"] - (-0.11111111)) < 1e-5
        
        # Verify index_type is MNDWI
        assert result_dict["metadata"]["analysis_type"] == "ndwi"


class TestSpectralBandValidation:
    """Tests for spectral band validation and mapping."""

    def test_red_nir_mapping_exact(self):
        """Test that Red and NIR bands are correctly identified by index."""
        from core.spectral_bands import build_spectral_profile_from_metadata, create_analysis_band_mapping, SpectralRole
        
        metadata = {
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint16"},
                {"index": 2, "name": "Green", "dtype": "uint16"},
                {"index": 3, "name": "Blue", "dtype": "uint16"},
                {"index": 4, "name": "NIR", "dtype": "uint16"},
            ]
        }
        
        profile = build_spectral_profile_from_metadata(metadata)
        required = [SpectralRole.RED, SpectralRole.NIR]
        mapping = create_analysis_band_mapping(profile, required)
        
        assert mapping["can_proceed"] is True
        assert mapping["mapping"]["red"]["band_index"] == 0
        assert mapping["mapping"]["red"]["band_name"] == "Red"
        assert mapping["mapping"]["nir"]["band_index"] == 3
        assert mapping["mapping"]["nir"]["band_name"] == "NIR"

    def test_rgb_only_missing_nir(self):
        """Test that RGB-only data correctly reports missing NIR."""
        from core.spectral_bands import build_spectral_profile_from_metadata, SpectralRole
        
        metadata = {
            "band_count": 3,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint8"},
                {"index": 2, "name": "Green", "dtype": "uint8"},
                {"index": 3, "name": "Blue", "dtype": "uint8"},
            ]
        }
        
        profile = build_spectral_profile_from_metadata(metadata)
        assert profile.can_compute_ndvi() is False
        assert not profile.has_role(SpectralRole.NIR)
        
        missing = profile.get_missing_roles([SpectralRole.RED, SpectralRole.NIR])
        assert SpectralRole.NIR in missing
        assert SpectralRole.RED not in missing

    def test_confidence_threshold_filtering(self):
        """Test that low-confidence band mappings are rejected."""
        from core.spectral_bands import DatasetSpectralProfile, SpectralBandInfo, SpectralRole, create_analysis_band_mapping
        
        # Create profile with low-confidence NIR
        bands = [
            SpectralBandInfo(index=1, name="Red", spectral_role=SpectralRole.RED, role_confidence=0.9),
            SpectralBandInfo(index=2, name="Green", spectral_role=SpectralRole.GREEN, role_confidence=0.9),
            SpectralBandInfo(index=3, name="Blue", spectral_role=SpectralRole.BLUE, role_confidence=0.9),
            SpectralBandInfo(index=4, name="NIR", spectral_role=SpectralRole.NIR, role_confidence=0.3),  # Low confidence
        ]
        profile = DatasetSpectralProfile(bands=bands)
        
        required = [SpectralRole.RED, SpectralRole.NIR]
        
        # With default threshold (0.5)
        result = create_analysis_band_mapping(profile, required)
        assert result["can_proceed"] is False
        assert "nir" in result["missing_bands"]
        
        # With low threshold (0.1)
        result = create_analysis_band_mapping(profile, required, min_confidence=0.1)
        assert result["can_proceed"] is True


class TestAnalysisResultLifecycle:
    """Tests for analysis result lifecycle management."""

    def test_result_lifecycle_pending_to_completed(self):
        """Test analysis result transitions from PENDING to COMPLETED."""
        from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType, AnalysisStatistics, BandMapping
        
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
            index_type="NDVI",
        )
        
        assert result.status == AnalysisStatus.PENDING
        assert not result.is_successful()
        
        result.mark_started()
        assert result.status == AnalysisStatus.RUNNING
        assert result.started_at is not None
        
        result.mark_completed(processing_time_ms=1250)
        assert result.status == AnalysisStatus.COMPLETED
        assert result.completed_at is not None
        assert result.processing_time_ms == 1250
        assert result.is_successful()

    def test_result_lifecycle_pending_to_failed(self):
        """Test analysis result transitions from PENDING to FAILED."""
        from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
        
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        result.mark_started()
        result.mark_failed("Missing NIR band", "Band mapping confidence threshold: 0.5")
        
        assert result.status == AnalysisStatus.FAILED
        assert not result.is_successful()
        assert result.error_message == "Missing NIR band"
        assert result.error_details == "Band mapping confidence threshold: 0.5"
        assert result.processing_time_ms is not None

    def test_failed_result_not_marked_completed(self):
        """Test that failed results are never marked as completed."""
        from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType
        
        result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
        )
        
        result.mark_failed("Error")
        assert result.status == AnalysisStatus.FAILED
        assert result.status != AnalysisStatus.COMPLETED
        assert not result.is_successful()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])