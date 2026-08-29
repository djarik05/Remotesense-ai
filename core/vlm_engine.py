import os
import base64
import json
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

from config import config


class VLMEngine(ABC):
    """Abstract base class for Vision-Language Model engines."""
    
    @abstractmethod
    def analyze(self, image: np.ndarray, question: str, history: List[Dict[str, str]] = None) -> str:
        """Analyze image with question and conversation history."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the VLM is available/configured."""
        pass
    
    def _prepare_image_for_vlm(self, image: np.ndarray, max_dimension: int = 1024) -> np.ndarray:
        """Resize image for VLM API while maintaining aspect ratio."""
        h, w = image.shape[:2]
        if max(h, w) > max_dimension:
            scale = max_dimension / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode numpy array image to base64 string."""
        image = self._prepare_image_for_vlm(image)
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        pil_image = Image.fromarray(image)
        buffered = BytesIO()
        pil_image.save(buffered, format="JPEG", quality=85)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    def _format_history(self, history: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Format conversation history for VLM."""
        if not history:
            return []
        
        formatted = []
        for msg in history:
            if msg.get("role") in ("user", "assistant"):
                formatted.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        return formatted


class OpenAIEngine(VLMEngine):
    """OpenAI GPT-4V / GPT-4o engine."""
    
    def __init__(self, api_key: str = None, model: str = "gpt-4o", base_url: str = None):
        self.api_key = api_key or os.getenv("VLM_API_KEY")
        self.model = model or os.getenv("VLM_MODEL", "gpt-4o")
        self.base_url = base_url or os.getenv("VLM_BASE_URL")
        self.client = None
        self._init_client()
    
    def _init_client(self):
        """Initialize OpenAI client."""
        if not self.api_key or _is_placeholder_key(self.api_key):
            return
        
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url if self.base_url else None
            )
        except ImportError:
            pass
        except Exception:
            self.client = None
    
    def is_available(self) -> bool:
        return self.client is not None and bool(self.api_key) and not _is_placeholder_key(self.api_key)
    
    def analyze(self, image: np.ndarray, question: str, history: List[Dict[str, str]] = None) -> str:
        if not self.is_available():
            return "VLM not configured. Please set a valid VLM_API_KEY environment variable."
        
        try:
            base64_image = self._encode_image(image)
            
            messages = [
                {
                    "role": "system",
                    "content": config.DEFAULT_SYSTEM_PROMPT
                }
            ]
            
            if history:
                for msg in history:
                    if msg.get("role") in ("user", "assistant"):
                        messages.append({
                            "role": msg["role"],
                            "content": msg["content"]
                        })
            
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            })
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1000,
                temperature=0.3
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error analyzing image: {str(e)}"


class MockEngine(VLMEngine):
    """Mock engine for testing without API key."""
    
    def __init__(self):
        pass
    
    def is_available(self) -> bool:
        return True
    
    def analyze(self, image: np.ndarray, question: str, history: List[Dict[str, str]] = None) -> str:
        h, w = image.shape[:2]
        bands = image.shape[2] if len(image.shape) == 3 else 1
        
        question_lower = question.lower()
        
        if "describe" in question_lower or "what" in question_lower and "see" in question_lower:
            return (f"This satellite image ({w}x{h} pixels, {bands} bands) shows a landscape with "
                    f"various land cover types. Visible features include areas that appear to be "
                    f"vegetation (green tones), possible built-up/urban areas (gray/white tones), "
                    f"and potentially bare soil or water bodies. This is a visual interpretation "
                    f"based on RGB color analysis.")
        
        elif "vegetation" in question_lower or "plant" in question_lower or "green" in question_lower:
            return ("Based on visual analysis, vegetation appears to be concentrated in areas "
                    "showing green coloration in the image. The density and extent vary across "
                    "the scene. Note: True vegetation analysis requires Near-Infrared (NIR) bands "
                    "for NDVI calculation, which is not available in standard RGB imagery.")
        
        elif "water" in question_lower or "river" in question_lower or "lake" in question_lower:
            return ("Areas with dark blue or black tones may indicate water bodies. However, "
                    "shadows can appear similar in RGB imagery. Definitive water detection requires "
                    "spectral indices like NDWI using Green and NIR/SWIR bands.")
        
        elif "urban" in question_lower or "built" in question_lower or "city" in question_lower:
            return ("Light gray, white, or geometric patterns in the image suggest built-up or "
                    "urban areas. These interpretations are based on visual texture and color "
                    "patterns in RGB imagery.")
        
        elif "ndvi" in question_lower or "vegetation index" in question_lower:
            return ("True NDVI (Normalized Difference Vegetation Index) calculation requires "
                    "Red and Near-Infrared (NIR) spectral bands. The current image appears to be "
                    "RGB only (3 bands), which does not contain the NIR band needed for NDVI. "
                    "NDVI analysis will be available in future phases with appropriate multispectral data.")
        
        elif "land cover" in question_lower or "classification" in question_lower:
            return ("Visual land cover interpretation suggests multiple classes: vegetation (green), "
                    "possible urban/built-up (gray/white), bare soil (brown/tan), and potential "
                    "water (dark blue/black). This is a qualitative visual assessment, not a "
                    "quantitative classification.")
        
        else:
            return (f"I can see this {w}x{h} satellite image. Based on visual analysis, "
                    f"I observe various land cover features. For more specific analysis, "
                    f"please ask about particular features like vegetation, water bodies, "
                    f"urban areas, or land cover patterns. Quantitative remote sensing "
                    f"analysis requires multispectral data with appropriate spectral bands.")


def _is_placeholder_key(api_key: str) -> bool:
    """Check if API key is a placeholder value."""
    if not api_key:
        return True
    placeholder_patterns = [
        "your_",
        "placeholder",
        "test_key",
        "dummy",
        "xxxx",
        "sk-xxxx",
        "sk-your",
    ]
    api_key_lower = api_key.lower()
    return any(pattern in api_key_lower for pattern in placeholder_patterns)


def create_vlm_engine(provider: str = "openai", api_key: str = None, **kwargs) -> VLMEngine:
    """Factory function to create VLM engine."""
    if provider.lower() == "openai":
        if _is_placeholder_key(api_key or kwargs.get("api_key", "")):
            return MockEngine()
        return OpenAIEngine(api_key=api_key, **kwargs)
    elif provider.lower() == "mock":
        return MockEngine()
    else:
        return MockEngine()