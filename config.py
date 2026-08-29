import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    APP_TITLE = "RemoteSense AI"
    APP_SUBTITLE = "Interactive Vision-Language Assistant for Satellite Imagery"
    
    SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
    MAX_IMAGE_SIZE_MB = 50
    MAX_IMAGE_DIMENSION = 4096
    
    VLM_PROVIDER = os.getenv("VLM_PROVIDER", "openai")
    VLM_MODEL = os.getenv("VLM_MODEL", "gpt-4o")
    VLM_API_KEY = os.getenv("VLM_API_KEY", "")
    VLM_BASE_URL = os.getenv("VLM_BASE_URL", "")
    
    # Supabase Configuration
    SUPABASE_URL = os.getenv("SUPABASE_URL", "")
    SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
    SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    SUPABASE_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "satellite-images")
    
    TEMP_DIR = Path(__file__).parent / "data" / "temp"
    SAMPLE_DATA_DIR = Path(__file__).parent / "data" / "sample_data"
    
    DEFAULT_SYSTEM_PROMPT = """You are RemoteSense AI, an expert satellite imagery analyst. 
You analyze satellite and remote sensing images to provide accurate, grounded insights.
Always base your responses on what is actually visible in the image.
Use appropriate scientific language and acknowledge uncertainty when needed.
Distinguish between visual interpretation and quantitative measurement.
If asked about specific indices (NDVI, NDWI, etc.), explain what spectral bands are required."""
    
    BAND_NAMES = {
        1: "Red",
        2: "Green", 
        3: "Blue",
        4: "NIR",
        5: "SWIR1",
        6: "SWIR2",
        7: "Panchromatic",
        8: "Cirrus",
        9: "Thermal"
    }

config = Config()