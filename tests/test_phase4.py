"""Phase 4 tests: New indices, multi-image comparison, Graph Memory enhancements."""
import pytest
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

from tools import NDVITool, NDWITool, EVITool, SAVITool, VARITool, NDBITool, NDSITool, get_tool_registry
from core.analysis_result import AnalysisType, AnalysisParameters, AnalysisStatus, AnalysisResult, BandMapping, AnalysisStatistics
from core.spectral_bands import (
    DatasetSpectralProfile, SpectralBandInfo, SpectralRole, 
    build_spectral_profile_from_metadata, create_analysis_band_mapping
)
from core.graph_memory import GraphNode, GraphEdge, GraphMemory, GraphNodeType, GraphEdgeType, EntityType
from core.orchestrator import Orchestrator, IntentType, Intent


class TestNewIndicesDeterministic:
    """Tests for new scientific indices with known expected values."""
    
    @classmethod
    def setup_class(cls):
        """Set up test fixtures with known test data."""
        # Create test image with Red, Green, Blue, NIR, SWIR1 bands (5 bands)
        cls.test_image_4x4 = np.zeros((4, 4, 5), dtype=np.float32)
        # Band 0: Red
        cls.test_image_4x4[:, :, 0] = np.array([
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
            [0.1, 0.2, 0.3, 0.4],
        ], dtype=np.float32)
        # Band 1: Green
        cls.test_image_4x4[:, :, 1] = np.array([
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5],
            [0.2, 0.3, 0.4, 0.5],
        ], dtype=np.float32)
        # Band 2: Blue
        cls.test_image_4x4[:, :, 2] = np.array([
            [0.05, 0.1, 0.15, 0.2],
            [0.05, 0.1, 0.15, 0.2],
            [0.05, 0.1, 0.15, 0.2],
            [0.05, 0.1, 0.15, 0.2],
        ], dtype=np.float32)
        # Band 3: NIR
        cls.test_image_4x4[:, :, 3] = np.array([
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
            [0.5, 0.6, 0.7, 0.8],
        ], dtype=np.float32)
        # Band 4: SWIR1
        cls.test_image_4x4[:, :, 4] = np.array([
            [0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6],
            [0.3, 0.4, 0.5, 0.6],
        ], dtype=np.float32)
        
        cls.test_metadata = {
            "file_name": "test_indices.tif",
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

    def _get_profile(self):
        return build_spectral_profile_from_metadata(self.test_metadata)

    def test_evi_calculation_exact_values(self):
        """Test EVI calculation produces expected values."""
        tool = EVITool()
        profile = self._get_profile()
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile)
        
        evi_data = result_dict["evi_data"]
        stats = result_dict["statistics"]
        
        # EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
        # Pixel (0,0): 2.5 * (0.5 - 0.1) / (0.5 + 0.6 - 0.375 + 1) = 2.5 * 0.4 / 1.725 = 0.5797...
        expected_evi_00 = 2.5 * (0.5 - 0.1) / (0.5 + 6*0.1 - 7.5*0.05 + 1)
        np.testing.assert_allclose(evi_data[0, 0], expected_evi_00, rtol=1e-5)
        
        assert stats["valid_pixel_count"] == 16
        assert stats["total_pixels"] == 16

    def test_savi_calculation_exact_values(self):
        """Test SAVI calculation produces expected values."""
        tool = SAVITool()
        profile = self._get_profile()
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        # Test with default L=0.5
        params = AnalysisParameters(soil_adjustment_factor=0.5)
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile, params)
        
        savi_data = result_dict["savi_data"]
        stats = result_dict["statistics"]
        
        # SAVI = (NIR - Red) / (NIR + Red + L) * (1 + L) with L=0.5
        # Pixel (0,0): (0.5 - 0.1) / (0.5 + 0.1 + 0.5) * 1.5 = 0.4 / 1.1 * 1.5 = 0.5454...
        expected_savi_00 = (0.5 - 0.1) / (0.5 + 0.1 + 0.5) * 1.5
        np.testing.assert_allclose(savi_data[0, 0], expected_savi_00, rtol=1e-5)
        
        assert stats["valid_pixel_count"] == 16

    def test_vari_calculation_exact_values(self):
        """Test VARI calculation produces expected values."""
        tool = VARITool()
        profile = self._get_profile()
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile)
        
        vari_data = result_dict["vari_data"]
        stats = result_dict["statistics"]
        
        # VARI = (Green - Red) / (Green + Red - Blue)
        # Pixel (0,0): (0.2 - 0.1) / (0.2 + 0.1 - 0.05) = 0.1 / 0.25 = 0.4
        expected_vari_00 = (0.2 - 0.1) / (0.2 + 0.1 - 0.05)
        np.testing.assert_allclose(vari_data[0, 0], expected_vari_00, rtol=1e-5)
        
        assert stats["valid_pixel_count"] == 16

    def test_ndbi_calculation_exact_values(self):
        """Test NDBI calculation produces expected values."""
        tool = NDBITool()
        profile = self._get_profile()
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile)
        
        ndbi_data = result_dict["ndbi_data"]
        stats = result_dict["statistics"]
        
        # NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
        # Pixel (0,0): (0.3 - 0.5) / (0.3 + 0.5) = -0.2 / 0.8 = -0.25
        expected_ndbi_00 = (0.3 - 0.5) / (0.3 + 0.5)
        np.testing.assert_allclose(ndbi_data[0, 0], expected_ndbi_00, rtol=1e-5)
        
        assert stats["valid_pixel_count"] == 16

    def test_ndsi_calculation_exact_values(self):
        """Test NDSI calculation produces expected values."""
        tool = NDSITool()
        profile = self._get_profile()
        
        validation = tool.validate_bands(profile)
        assert validation["can_proceed"] is True
        
        result_dict, _ = tool.execute(self.test_image_4x4, self.test_metadata, profile)
        
        ndsi_data = result_dict["ndsi_data"]
        stats = result_dict["statistics"]
        
        # NDSI = (Green - SWIR1) / (Green + SWIR1)
        # Pixel (0,0): (0.2 - 0.3) / (0.2 + 0.3) = -0.1 / 0.5 = -0.2
        expected_ndsi_00 = (0.2 - 0.3) / (0.2 + 0.3)
        np.testing.assert_allclose(ndsi_data[0, 0], expected_ndsi_00, rtol=1e-5)
        
        assert stats["valid_pixel_count"] == 16


class TestToolRegistry:
    """Tests for the analysis tool registry."""
    
    def test_registry_contains_all_tools(self):
        """Test that all expected tools are registered."""
        registry = get_tool_registry()
        tools = registry.list_tools()
        
        tool_names = [t["name"] for t in tools]
        expected = ["ndvi", "ndwi", "evi", "savi", "vari", "ndbi", "ndsi"]
        
        for exp in expected:
            assert exp in tool_names, f"Missing tool: {exp}"
    
    def test_tool_capability_info(self):
        """Test that capability info is properly exposed."""
        registry = get_tool_registry()
        
        ndvi_cap = registry.get_capability("ndvi")
        assert ndvi_cap is not None
        assert ndvi_cap.index_name == "NDVI"
        assert ndvi_cap.analysis_type == AnalysisType.NDVI
        assert SpectralRole.RED in ndvi_cap.required_roles
        assert SpectralRole.NIR in ndvi_cap.required_roles
    
    def test_find_tools_for_roles(self):
        """Test finding tools compatible with available roles."""
        registry = get_tool_registry()
        
        # RGB only
        rgb_tools = registry.find_tools_for_roles(["red", "green", "blue"])
        assert "vari" in rgb_tools
        assert "ndvi" not in rgb_tools  # needs NIR
        
        # Red + NIR
        rnir_tools = registry.find_tools_for_roles(["red", "nir"])
        assert "ndvi" in rnir_tools
        assert "savi" in rnir_tools
        assert "vari" not in rnir_tools  # needs green, blue
        
        # Full set
        all_tools = registry.find_tools_for_roles(["red", "green", "blue", "nir", "swir1"])
        assert len(all_tools) == 7  # all tools


class TestMultiImageOrchestrator:
    """Tests for multi-image support in orchestrator."""
    
    def setup_method(self):
        self.orchestrator = Orchestrator()
        
        # Create test metadata for two different images
        self.meta1 = {
            "file_name": "image1.tif",
            "width": 100, "height": 100, "band_count": 4,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint16", "description": "Red band"},
                {"index": 2, "name": "Green", "dtype": "uint16", "description": "Green band"},
                {"index": 3, "name": "Blue", "dtype": "uint16", "description": "Blue band"},
                {"index": 4, "name": "NIR", "dtype": "uint16", "description": "Near Infrared"},
            ],
            "format": "GeoTIFF", "is_georeferenced": True, "crs": "EPSG:32633"
        }
        
        self.meta2 = {
            "file_name": "image2.tif",
            "width": 100, "height": 100, "band_count": 4,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint16", "description": "Red band"},
                {"index": 2, "name": "Green", "dtype": "uint16", "description": "Green band"},
                {"index": 3, "name": "Blue", "dtype": "uint16", "description": "Blue band"},
                {"index": 4, "name": "NIR", "dtype": "uint16", "description": "Near Infrared"},
            ],
            "format": "GeoTIFF", "is_georeferenced": True, "crs": "EPSG:32633"
        }
        
        self.img_data1 = np.random.rand(100, 100, 4).astype(np.float32)
        self.img_data2 = np.random.rand(100, 100, 4).astype(np.float32)
    
    def test_add_session_images(self):
        """Test adding multiple images to session."""
        self.orchestrator.add_session_image("img1", self.meta1, self.img_data1)
        self.orchestrator.add_session_image("img2", self.meta2, self.img_data2)
        
        assert len(self.orchestrator.get_session_image_ids()) == 2
        assert "img1" in self.orchestrator.get_session_image_ids()
        assert "img2" in self.orchestrator.get_session_image_ids()
    
    def test_set_active_image(self):
        """Test switching active image."""
        self.orchestrator.add_session_image("img1", self.meta1, self.img_data1)
        self.orchestrator.add_session_image("img2", self.meta2, self.img_data2)
        
        # First image should be active by default
        assert self.orchestrator.context.current_image_id == "img1"
        
        # Switch to second image
        self.orchestrator.set_active_image("img2", self.meta2, self.img_data2)
        assert self.orchestrator.context.current_image_id == "img2"
        assert self.orchestrator.context.current_image_metadata["file_name"] == "image2.tif"
    
    def test_remove_session_image(self):
        """Test removing image from session."""
        self.orchestrator.add_session_image("img1", self.meta1, self.img_data1)
        self.orchestrator.add_session_image("img2", self.meta2, self.img_data2)
        
        self.orchestrator.remove_session_image("img1")
        assert "img1" not in self.orchestrator.get_session_image_ids()
        assert self.orchestrator.context.current_image_id == "img2"  # Switched to remaining
    
    def test_comparison_intent_detection(self):
        """Test that comparison queries are detected."""
        self.orchestrator.add_session_image("img1", self.meta1, self.img_data1)
        self.orchestrator.add_session_image("img2", self.meta2, self.img_data2)
        
        intent = self.orchestrator.classify_intent("Compare NDVI between the two images", 
                                                     self.meta1, 
                                                     {"img1": self.meta1, "img2": self.meta2})
        
        assert intent.type == IntentType.COMPARISON
        assert intent.suggested_tool == "ndvi"
        assert len(intent.target_image_ids) >= 2
    
    def test_image_management_intent(self):
        """Test image management intent detection."""
        intent = self.orchestrator.classify_intent("Switch to the other image", self.meta1)
        assert intent.type == IntentType.IMAGE_MANAGEMENT
    
    def test_check_image_compatibility(self):
        """Test image compatibility checking."""
        self.orchestrator.add_session_image("img1", self.meta1, self.img_data1)
        self.orchestrator.add_session_image("img2", self.meta2, self.img_data2)
        
        compat = self.orchestrator.check_image_compatibility("img1", "img2")
        
        assert compat["compatible"] is True
        assert "ndvi" in compat["common_analyses"]
        assert compat["image_1"]["crs"] == compat["image_2"]["crs"]
    
    def test_incompatible_crs(self):
        """Test detection of incompatible CRS."""
        meta_diff_crs = self.meta2.copy()
        meta_diff_crs["crs"] = "EPSG:4326"  # Different CRS
        
        self.orchestrator.add_session_image("img1", self.meta1, self.img_data1)
        self.orchestrator.add_session_image("img2_diff", meta_diff_crs, self.img_data2)
        
        compat = self.orchestrator.check_image_compatibility("img1", "img2_diff")
        
        assert compat["compatible"] is False
        assert any("CRS" in issue for issue in compat["issues"])


class TestGraphMemoryComparison:
    """Tests for Graph Memory comparison operations."""
    
    def setup_method(self):
        from core.graph_memory import GraphMemory, GraphNode, GraphEdge
        self.graph = GraphMemory(session_id="test_session")
    
    def test_comparison_node_type(self):
        """Test that COMPARISON node type exists."""
        from core.graph_memory import GraphNodeType
        assert GraphNodeType.COMPARISON.value == "comparison"
        assert GraphNodeType.COMPARISON_RESULT.value == "comparison_result"
    
    def test_comparison_edge_types(self):
        """Test that comparison edge types exist."""
        from core.graph_memory import GraphEdgeType
        assert GraphEdgeType.COMPARED_WITH.value == "compared_with"
        assert GraphEdgeType.COMPARISON_OF.value == "comparison_of"
    
    def test_edge_inverse_mapping(self):
        """Test inverse edge type mapping for comparison edges."""
        from core.graph_memory import get_inverse_edge_type, GraphEdgeType
        assert get_inverse_edge_type(GraphEdgeType.COMPARED_WITH) == GraphEdgeType.COMPARED_WITH
        assert get_inverse_edge_type(GraphEdgeType.COMPARISON_OF) == GraphEdgeType.COMPARISON_OF


class TestAnalysisResultVLMGrounding:
    """Tests for VLM grounding and scientific explainability."""
    
    def setup_method(self):
        self.result = AnalysisResult(
            session_id="test-session",
            image_id="test-image",
            analysis_type=AnalysisType.NDVI,
            index_type="NDVI",
            tool_name="ndvi",
            tool_version="1.0.0",
            status=AnalysisStatus.COMPLETED,
            source_band_mapping=[
                BandMapping(role="red", band_index=0, band_name="Red", confidence=0.9, source="metadata"),
                BandMapping(role="nir", band_index=3, band_name="NIR", confidence=0.9, source="metadata"),
            ],
            statistics=AnalysisStatistics(
                mean=0.45, min=-0.1, max=0.8, std=0.15,
                valid_pixel_count=10000, total_pixels=10000, coverage_percentage=100.0,
                vegetation_percentage=65.0, water_percentage=5.0, bare_percentage=30.0
            ),
            processing_time_ms=1250,
        )
    
    def test_summary_includes_limitations(self):
        """Test that VLM summary includes scientific limitations."""
        summary = self.result.get_summary_for_vlm()
        
        assert "Scientific Limitations" in summary
        assert "saturates" in summary.lower() or "soil" in summary.lower()
    
    def test_summary_includes_provenance(self):
        """Test that VLM summary includes band mapping provenance."""
        summary = self.result.get_summary_for_vlm()
        
        assert "Band Mapping" in summary
        assert "Red" in summary
        assert "NIR" in summary
        assert "confidence: 0.9" in summary
        assert "source: metadata" in summary
    
    def test_summary_includes_processing_time(self):
        """Test that processing time is included."""
        summary = self.result.get_summary_for_vlm()
        assert "1250 ms" in summary or "Processing Time" in summary
    
    def test_all_index_types_have_limitations(self):
        """Test that all index types have specific limitations."""
        for atype in AnalysisType:
            if atype == AnalysisType.CUSTOM:
                continue
            result = AnalysisResult(
                session_id="test", image_id="test",
                analysis_type=atype, index_type=atype.value.upper(),
                tool_name=atype.value, tool_version="1.0.0",
                status=AnalysisStatus.COMPLETED,
            )
            summary = result.get_summary_for_vlm()
            assert "Scientific Limitations" in summary
            # Should have non-generic limitations
            assert len(summary.split("Scientific Limitations:")[-1].strip()) > 20


class TestAnalysisStatisticsEnhancements:
    """Tests for enhanced AnalysisStatistics with custom classification."""
    
    def test_custom_classification_storage(self):
        """Test that custom classification percentages are stored."""
        stats = AnalysisStatistics(
            vegetation_percentage=65.0,
            custom_classification={
                "sparse_vegetation_percentage": 20.0,
                "non_vegetated_percentage": 15.0,
            }
        )
        
        d = stats.to_dict()
        assert "custom_classification" in d
        assert d["custom_classification"]["sparse_vegetation_percentage"] == 20.0
    
    def test_roundtrip_custom_classification(self):
        """Test round-trip serialization of custom classification."""
        stats = AnalysisStatistics(
            vegetation_percentage=65.0,
            custom_classification={"test_key": 42.5}
        )
        
        d = stats.to_dict()
        stats2 = AnalysisStatistics.from_dict(d)
        assert stats2.custom_classification["test_key"] == 42.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])