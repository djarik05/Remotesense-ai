"""Integration tests for app workflow."""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os
from pathlib import Path

# Mock streamlit for testing app functions
@pytest.fixture
def mock_streamlit():
    with patch('app.st') as mock_st:
        # Create a proper session_state that supports attribute access
        class SessionState(dict):
            def __getattr__(self, name):
                return self.get(name)
            def __setattr__(self, name, value):
                self[name] = value
        
        mock_st.session_state = SessionState()
        mock_st.set_page_config = Mock()
        mock_st.markdown = Mock()
        mock_st.columns = Mock(return_value=[Mock(), Mock()])
        mock_st.button = Mock(return_value=False)
        mock_st.slider = Mock(return_value=0.5)
        mock_st.image = Mock()
        mock_st.info = Mock()
        mock_st.success = Mock()
        mock_st.error = Mock()
        mock_st.warning = Mock()
        mock_st.caption = Mock()
        
        # Mock expander context manager
        mock_expander = Mock()
        mock_expander.__enter__ = Mock(return_value=mock_expander)
        mock_expander.__exit__ = Mock(return_value=None)
        mock_st.expander = Mock(return_value=mock_expander)
        
        # Mock chat_message context manager
        mock_chat_msg = Mock()
        mock_chat_msg.__enter__ = Mock(return_value=mock_chat_msg)
        mock_chat_msg.__exit__ = Mock(return_value=None)
        mock_st.chat_message = Mock(return_value=mock_chat_msg)
        
        mock_st.chat_input = Mock(return_value=None)
        
        # Mock spinner context manager
        mock_spinner = Mock()
        mock_spinner.__enter__ = Mock(return_value=mock_spinner)
        mock_spinner.__exit__ = Mock(return_value=None)
        mock_st.spinner = Mock(return_value=mock_spinner)
        
        mock_st.rerun = Mock()
        mock_st.file_uploader = Mock(return_value=None)
        mock_st.selectbox = Mock()
        
        # Mock sidebar
        mock_sidebar = Mock()
        mock_sidebar.__enter__ = Mock(return_value=mock_sidebar)
        mock_sidebar.__exit__ = Mock(return_value=None)
        mock_st.sidebar = mock_sidebar
        
        # Mock container
        mock_container = Mock()
        mock_container.__enter__ = Mock(return_value=mock_container)
        mock_container.__exit__ = Mock(return_value=None)
        mock_st.container = Mock(return_value=mock_container)
        
        yield mock_st


class TestAppWorkflow:
    """Tests for app workflow functions."""
    
    def test_init_session_state(self, mock_streamlit):
        """Test session state initialization."""
        from app import init_session_state
        
        init_session_state()
        
        assert "parser" in mock_streamlit.session_state
        assert "orchestrator" in mock_streamlit.session_state
        assert "vlm_engine" in mock_streamlit.session_state
        assert "session_service" in mock_streamlit.session_state
        assert mock_streamlit.session_state["current_image"] is None
        assert mock_streamlit.session_state["chat_history"] == []
        assert mock_streamlit.session_state["processing"] is False
    
    def test_reset_analysis(self, mock_streamlit):
        """Test analysis reset."""
        from app import init_session_state, reset_analysis
        from core import Orchestrator
        
        init_session_state()
        # Set up some state
        mock_streamlit.session_state.orchestrator = Orchestrator()
        mock_streamlit.session_state.orchestrator.update_context(
            metadata={"file_name": "test.jpg", "width": 100, "height": 100, "band_count": 3},
            image_data=np.zeros((100, 100, 3), dtype=np.uint8)
        )
        mock_streamlit.session_state.current_image = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_streamlit.session_state.chat_history = [{"role": "user", "content": "test"}]
        mock_streamlit.session_state.session_id = None
        mock_streamlit.session_state.persistence_available = False
        
        reset_analysis()
        
        assert mock_streamlit.session_state.current_image is None
        assert mock_streamlit.session_state.chat_history == []
        assert mock_streamlit.session_state.session_id is None
        assert mock_streamlit.session_state.orchestrator.get_context_summary() == "No image loaded."
    
    def test_format_metadata_value(self):
        from app import format_metadata_value
        
        assert format_metadata_value(None) == "Not available"
        assert format_metadata_value("test") == "test"
        assert format_metadata_value(123) == "123"
        assert format_metadata_value(None, "N/A") == "N/A"
    
    def test_format_resolution(self):
        from app import format_resolution
        
        assert format_resolution(None) == "Not available"
        assert format_resolution({}) == "Not available"
        assert format_resolution({"x": None, "y": None}) == "Not available"
        assert format_resolution({"x": 1.5, "y": 2.5, "unit": "m"}) == "1.5000 × 2.5000 m"
        assert format_resolution({"x": 0.0001, "y": 0.0001, "unit": "deg"}) == "0.0001 × 0.0001 deg"
    
    def test_build_metadata_from_record(self):
        from app import build_metadata_from_record
        
        record = {
            "original_filename": "test.jpg",
            "file_type": "JPEG",
            "width": 512,
            "height": 512,
            "band_count": 3,
            "crs": None,
            "bounds": None,
            "resolution_x": 10.0,
            "resolution_y": 10.0,
            "resolution_unit": "m",
            "dtype": "uint8",
            "nodata_value": None,
            "acquisition_date": None,
            "driver": "JPEG",
            "is_georeferenced": False,
            "bands_metadata": [{"index": 1, "name": "Red"}],
        }
        
        meta = build_metadata_from_record(record)
        assert meta["file_name"] == "test.jpg"
        assert meta["width"] == 512
        assert meta["band_count"] == 3
        assert meta["crs"] is None
        assert meta["resolution"] == {"x": 10.0, "y": 10.0, "unit": "m"}
    
    def test_build_metadata_from_record_no_resolution(self):
        from app import build_metadata_from_record
        
        record = {
            "original_filename": "test.jpg",
            "file_type": "JPEG",
            "width": 512,
            "height": 512,
            "band_count": 3,
            "crs": None,
            "bounds": None,
            "resolution_x": None,
            "resolution_y": None,
            "resolution_unit": None,
            "dtype": "uint8",
            "nodata_value": None,
            "acquisition_date": None,
            "driver": "JPEG",
            "is_georeferenced": False,
            "bands_metadata": [],
        }
        
        meta = build_metadata_from_record(record)
        assert meta["resolution"] is None


class TestEndToEndWorkflow:
    """Test complete workflow scenarios."""
    
    def test_image_upload_to_vlm_pipeline(self):
        """Test complete pipeline from image upload to VLM analysis."""
        from core import MetadataParser, Orchestrator, create_vlm_engine
        from config import config
        
        # 1. Parse image
        parser = MetadataParser()
        metadata = parser.parse("data/sample_data/test_satellite.jpg")
        image_data, _ = parser.read_image_data("data/sample_data/test_satellite.jpg")
        
        assert metadata["width"] == 512
        assert metadata["band_count"] == 3
        assert image_data.shape == (512, 512, 3)
        
        # 2. Set up orchestrator
        orchestrator = Orchestrator()
        orchestrator.update_context(metadata=metadata, image_data=image_data)
        
        # 3. Create VLM engine
        engine = create_vlm_engine(
            provider=config.VLM_PROVIDER,
            api_key=config.VLM_API_KEY,
            model=config.VLM_MODEL,
            base_url=config.VLM_BASE_URL
        )
        
        # 4. Classify intent
        intent = orchestrator.classify_intent("Describe this satellite image", metadata)
        assert intent.type.value == "general_vlm"
        
        # 5. Analyze with VLM
        context_summary = orchestrator.get_context_summary()
        response = engine.analyze(image_data, f"{context_summary}\n\nUser Question: Describe this satellite image", [])
        
        assert isinstance(response, str)
        assert len(response) > 0
        assert "512x512" in response
        
        # 6. Follow-up question
        orchestrator.update_context(user_message="Describe this satellite image", assistant_response=response)
        intent2 = orchestrator.classify_intent("Where is vegetation?", metadata)
        assert intent2.type.value == "vegetation"
        
        tool_msg = orchestrator.get_tool_message(intent2, metadata)
        assert "NIR" in tool_msg
        # New architecture: no VARI fallback, proper spectral role message
        assert "Cannot compute NDVI" in tool_msg
        assert "multispectral data" in tool_msg
        
        history = [
            {"role": "user", "content": "Describe this satellite image"},
            {"role": "assistant", "content": response}
        ]
        response2 = engine.analyze(image_data, f"{orchestrator.get_context_summary()}\n\nUser Question: Where is vegetation?", history)
        full_response2 = tool_msg + "\n\n" + response2
        
        assert "NIR" in full_response2
        assert "vegetation" in full_response2.lower()
    
    def test_new_analysis_isolation(self):
        """Test that new analysis properly isolates from previous."""
        from core import MetadataParser, Orchestrator, create_vlm_engine
        from config import config
        
        parser = MetadataParser()
        metadata = parser.parse("data/sample_data/test_satellite.jpg")
        image_data, _ = parser.read_image_data("data/sample_data/test_satellite.jpg")
        
        orchestrator = Orchestrator()
        orchestrator.update_context(metadata=metadata, image_data=image_data)
        orchestrator.update_context(user_message="Question about image A", assistant_response="Answer about image A")
        
        engine = create_vlm_engine(
            provider=config.VLM_PROVIDER,
            api_key=config.VLM_API_KEY,
            model=config.VLM_MODEL,
            base_url=config.VLM_BASE_URL
        )
        
        # Simulate new analysis
        orchestrator.reset_context()
        
        # Verify context is cleared
        assert orchestrator.get_context_summary() == "No image loaded."
        assert len(orchestrator.context.conversation_history) == 0
        
        # New image would be processed fresh
        new_metadata = {"file_name": "new.jpg", "width": 256, "height": 256, "band_count": 3}
        orchestrator.update_context(metadata=new_metadata, image_data=np.zeros((256, 256, 3), dtype=np.uint8))
        
        assert "new.jpg" in orchestrator.get_context_summary()
        assert "image A" not in orchestrator.get_context_summary()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])