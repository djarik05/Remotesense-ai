"""Tests for RemoteSense AI core functionality."""
import pytest
import numpy as np
from pathlib import Path

from core import MetadataParser, Orchestrator, create_vlm_engine
from config import config


class TestMetadataParser:
    """Tests for metadata extraction."""
    
    def setup_method(self):
        self.parser = MetadataParser()
        self.test_image = "data/sample_data/test_satellite.jpg"
    
    def test_parse_jpeg_metadata(self):
        """Test parsing standard JPEG image metadata."""
        metadata = self.parser.parse(self.test_image)
        
        assert metadata["file_name"] == "test_satellite.jpg"
        assert metadata["format"] == "JPEG"
        assert metadata["width"] == 512
        assert metadata["height"] == 512
        assert metadata["band_count"] == 3
        assert metadata["mode"] == "RGB"
        assert metadata["crs"] is None
        assert metadata["bounds"] is None
        assert metadata["resolution"] is None
        assert metadata["is_georeferenced"] is False
    
    def test_read_image_data(self):
        """Test reading image data as numpy array."""
        image_data, metadata = self.parser.read_image_data(self.test_image)
        
        assert isinstance(image_data, np.ndarray)
        assert image_data.shape == (512, 512, 3)
        assert image_data.dtype == np.uint8
    
    def test_get_rgb_preview(self):
        """Test getting RGB preview for display."""
        preview = self.parser.get_rgb_preview(self.test_image)
        
        assert isinstance(preview, np.ndarray)
        assert preview.shape == (512, 512, 3)
        assert preview.dtype == np.uint8
    
    def test_unsupported_format(self):
        """Test that unsupported formats raise error."""
        with pytest.raises(ValueError, match="Unsupported file format"):
            self.parser.parse("test.xyz")
    
    def test_corrupted_image(self):
        """Test that corrupted images raise error."""
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            f.write(b'not a real image')
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError):
                self.parser.parse(temp_path)
        finally:
            os.unlink(temp_path)


class TestOrchestrator:
    """Tests for intent classification and context management."""
    
    def setup_method(self):
        self.orchestrator = Orchestrator()
        # Use band names that will be recognized by the spectral role inference
        self.metadata = {
            "file_name": "test.jpg",
            "width": 512,
            "height": 512,
            "band_count": 3,
            "bands": [
                {"index": 1, "name": "Red", "dtype": "uint8"},
                {"index": 2, "name": "Green", "dtype": "uint8"},
                {"index": 3, "name": "Blue", "dtype": "uint8"},
            ],
            "format": "JPEG",
            "is_georeferenced": False,
        }
        self.image_data = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        self.orchestrator.update_context(metadata=self.metadata, image_data=self.image_data)
    
    def test_general_intent(self):
        """Test general VLM intent classification."""
        intent = self.orchestrator.classify_intent("Describe this satellite image", self.metadata)
        assert intent.type.value == "general_vlm"
        assert intent.confidence == 0.5
    
    def test_vegetation_intent(self):
        """Test vegetation intent classification."""
        intent = self.orchestrator.classify_intent("Where is vegetation?", self.metadata)
        assert intent.type.value == "vegetation"
        assert "red" in intent.required_roles
        assert "nir" in intent.required_roles
    
    def test_ndvi_intent(self):
        """Test NDVI intent classification."""
        intent = self.orchestrator.classify_intent("Calculate NDVI", self.metadata)
        assert intent.type.value == "vegetation"
        assert "red" in intent.required_roles
        assert "nir" in intent.required_roles
    
    def test_water_intent(self):
        """Test water intent classification."""
        intent = self.orchestrator.classify_intent("Are there water bodies?", self.metadata)
        assert intent.type.value == "water"
        assert "green" in intent.required_roles
        assert "nir" in intent.required_roles
    
    def test_context_summary(self):
        """Test context summary generation."""
        summary = self.orchestrator.get_context_summary()
        assert "test.jpg" in summary
        assert "512x512" in summary
        assert "3 bands" in summary
        assert "JPEG" in summary
        # New format includes identified spectral roles
        assert "red" in summary.lower()
        assert "green" in summary.lower()
        assert "blue" in summary.lower()
    
    def test_reset_context(self):
        """Test context reset."""
        self.orchestrator.reset_context()
        summary = self.orchestrator.get_context_summary()
        assert summary == "No image loaded."
    
    def test_conversation_history(self):
        """Test conversation history tracking."""
        self.orchestrator.update_context(user_message="Test question")
        self.orchestrator.update_context(assistant_response="Test answer")
        
        assert len(self.orchestrator.context.conversation_history) == 2
        assert self.orchestrator.context.conversation_history[0]["role"] == "user"
        assert self.orchestrator.context.conversation_history[1]["role"] == "assistant"
    
    def test_tool_message_vegetation(self):
        """Test tool message for vegetation without NIR."""
        intent = self.orchestrator.classify_intent("Where is vegetation?", self.metadata)
        msg = self.orchestrator.get_tool_message(intent, self.metadata)
        assert "NIR" in msg
        # New architecture: no VARI fallback mentioned, proper spectral role message
        assert "Cannot compute NDVI" in msg
        assert "multispectral data" in msg


class TestVLMEngine:
    """Tests for VLM engine."""
    
    def setup_method(self):
        self.engine = create_vlm_engine(
            provider=config.VLM_PROVIDER,
            api_key=config.VLM_API_KEY,
            model=config.VLM_MODEL,
            base_url=config.VLM_BASE_URL
        )
        self.test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    
    def test_mock_engine_created(self):
        """Test that mock engine is created for placeholder API key."""
        assert type(self.engine).__name__ == "MockEngine"
        assert self.engine.is_available() is True
    
    def test_mock_engine_analyze(self):
        """Test mock engine analysis."""
        response = self.engine.analyze(self.test_image, "Describe this image", [])
        assert isinstance(response, str)
        assert len(response) > 0
        assert "100x100" in response
        assert "3 bands" in response
    
    def test_mock_engine_vegetation(self):
        """Test mock engine vegetation response."""
        response = self.engine.analyze(self.test_image, "Where is vegetation?", [])
        assert "NIR" in response
        assert "vegetation" in response.lower()
    
    def test_mock_engine_ndvi(self):
        """Test mock engine NDVI response."""
        response = self.engine.analyze(self.test_image, "Calculate NDVI", [])
        assert "NIR" in response
        assert "NDVI" in response
    
    def test_image_encoding(self):
        """Test image base64 encoding."""
        encoded = self.engine._encode_image(self.test_image)
        assert isinstance(encoded, str)
        assert len(encoded) > 0
        
        # Verify valid base64
        import base64
        decoded = base64.b64decode(encoded)
        assert decoded[:2] == b'\xff\xd8'  # JPEG header
    
    def test_image_preparation(self):
        """Test image preparation for VLM."""
        # Test large image resizing
        large_image = np.random.randint(0, 255, (2000, 2000, 3), dtype=np.uint8)
        prepared = self.engine._prepare_image_for_vlm(large_image)
        assert max(prepared.shape[:2]) <= 1024
        
        # Test small image unchanged
        small_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        prepared = self.engine._prepare_image_for_vlm(small_image)
        assert prepared.shape == (100, 100, 3)


class TestConfig:
    """Tests for configuration."""
    
    def test_vlm_config(self):
        """Test VLM configuration."""
        assert config.VLM_PROVIDER == "openai"
        assert config.VLM_MODEL == "gpt-4o"
        assert config.VLM_API_KEY == "your_openai_api_key_here"
    
    def test_supabase_config(self):
        """Test Supabase configuration (not configured by default)."""
        assert config.SUPABASE_URL == ""
        assert config.SUPABASE_ANON_KEY == ""
        assert config.SUPABASE_SERVICE_ROLE_KEY == ""
        assert config.SUPABASE_STORAGE_BUCKET == "satellite-images"
    
    def test_system_prompt(self):
        """Test default system prompt."""
        assert "RemoteSense AI" in config.DEFAULT_SYSTEM_PROMPT
        assert "satellite imagery analyst" in config.DEFAULT_SYSTEM_PROMPT
        assert "NDVI" in config.DEFAULT_SYSTEM_PROMPT


if __name__ == "__main__":
    pytest.main([__file__, "-v"])