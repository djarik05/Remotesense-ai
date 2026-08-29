"""Storage service for Supabase Storage operations."""
import logging
import uuid
import time
from typing import Optional, Tuple
from pathlib import Path
from functools import wraps
from services.supabase_client import get_supabase_admin_client, is_supabase_admin_configured, config

logger = logging.getLogger(__name__)


def with_retry(max_retries: int = 3, base_delay: float = 1.0, max_delay: float = 10.0):
    """Decorator for retrying operations with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(f"{func.__name__} attempt {attempt + 1} failed: {type(e).__name__}. Retrying in {delay:.1f}s...")
                        time.sleep(delay)
                    else:
                        logger.error(f"{func.__name__} failed after {max_retries + 1} attempts: {type(last_exception).__name__}")
                        raise
            return None  # Should not reach here
        return wrapper
    return decorator


class StorageService:
    """Service for Supabase Storage operations."""
    
    def __init__(self):
        self._client = None
        self.bucket_name = config.SUPABASE_STORAGE_BUCKET
    
    def _get_client(self):
        if self._client is None:
            if not is_supabase_admin_configured():
                raise ValueError("Supabase admin client not configured. Set SUPABASE_SERVICE_ROLE_KEY in .env")
            self._client = get_supabase_admin_client()
        return self._client
    
    def _handle_error(self, operation: str, error: Exception) -> None:
        """Log error without exposing sensitive details."""
        logger.error(f"Storage {operation} failed: {type(error).__name__}")
    
    def _generate_storage_path(self, session_id: str, filename: str) -> Tuple[str, str]:
        """Generate storage path: satellite-images/session-id/image-id/filename"""
        image_id = str(uuid.uuid4())
        ext = Path(filename).suffix.lower()
        return f"{session_id}/{image_id}/original{ext}", image_id
    
    def _generate_analysis_path(self, session_id: str, image_id: str, 
                                 analysis_type: str, artifact_type: str, 
                                 extension: str = ".tif") -> str:
        """Generate storage path for analysis artifacts: satellite-images/session-id/image-id/analysis/{type}/{artifact}.ext"""
        artifact_id = str(uuid.uuid4())[:8]
        return f"{session_id}/{image_id}/analysis/{analysis_type}/{artifact_type}_{artifact_id}{extension}"
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def upload_image(self, session_id: str, file_data: bytes, filename: str) -> Tuple[str, str]:
        """
        Upload image to Supabase Storage.
        Returns (storage_path, image_id)
        """
        try:
            client = self._get_client()
            storage_path, image_id = self._generate_storage_path(session_id, filename)
            
            # Upload to storage
            result = client.storage.from_(self.bucket_name).upload(
                path=storage_path,
                file=file_data,
                file_options={"content-type": self._get_content_type(filename)}
            )
            
            if hasattr(result, 'error') and result.error:
                raise RuntimeError(f"Storage upload failed: {result.error}")
            
            return storage_path, image_id
        except Exception as e:
            self._handle_error("upload_image", e)
            raise
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def upload_analysis_artifact(self, session_id: str, image_id: str,
                                  analysis_type: str, artifact_type: str,
                                  file_data: bytes, extension: str = ".tif") -> str:
        """
        Upload analysis artifact (raster, visualization, mask, etc.) to Supabase Storage.
        Returns storage_path.
        """
        try:
            client = self._get_client()
            storage_path = self._generate_analysis_path(
                session_id, image_id, analysis_type, artifact_type, extension
            )
            
            content_type = self._get_content_type(f"artifact{extension}")
            
            result = client.storage.from_(self.bucket_name).upload(
                path=storage_path,
                file=file_data,
                file_options={"content-type": content_type}
            )
            
            if hasattr(result, 'error') and result.error:
                raise RuntimeError(f"Storage upload failed: {result.error}")
            
            return storage_path
        except Exception as e:
            self._handle_error("upload_analysis_artifact", e)
            raise
    
    def upload_analysis_raster(self, session_id: str, image_id: str,
                                analysis_type: str, raster_data: bytes,
                                extension: str = ".tif") -> str:
        """Upload raw analysis raster output (GeoTIFF, NPZ, etc.)."""
        return self.upload_analysis_artifact(
            session_id, image_id, analysis_type, "raster", raster_data, extension
        )
    
    def upload_analysis_visualization(self, session_id: str, image_id: str,
                                       analysis_type: str, image_data: bytes,
                                       extension: str = ".png") -> str:
        """Upload analysis visualization (PNG, JPG)."""
        return self.upload_analysis_artifact(
            session_id, image_id, analysis_type, "visualization", image_data, extension
        )
    
    def upload_analysis_mask(self, session_id: str, image_id: str,
                              analysis_type: str, mask_data: bytes,
                              extension: str = ".png") -> str:
        """Upload analysis mask (PNG)."""
        return self.upload_analysis_artifact(
            session_id, image_id, analysis_type, "mask", mask_data, extension
        )
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def download_image(self, storage_path: str) -> bytes:
        """Download image from Supabase Storage."""
        try:
            client = self._get_client()
            result = client.storage.from_(self.bucket_name).download(storage_path)
            if hasattr(result, 'error') and result.error:
                raise RuntimeError(f"Storage download failed: {result.error}")
            return result
        except Exception as e:
            self._handle_error("download_image", e)
            raise
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def download_artifact(self, storage_path: str) -> bytes:
        """Download analysis artifact from Supabase Storage."""
        return self.download_image(storage_path)  # Same implementation
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def get_public_url(self, storage_path: str) -> str:
        """Get public URL for an image or artifact."""
        try:
            client = self._get_client()
            result = client.storage.from_(self.bucket_name).get_public_url(storage_path)
            return result
        except Exception as e:
            self._handle_error("get_public_url", e)
            raise
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def delete_image(self, storage_path: str) -> bool:
        """Delete image from Supabase Storage."""
        try:
            client = self._get_client()
            result = client.storage.from_(self.bucket_name).remove([storage_path])
            if hasattr(result, 'error') and result.error:
                raise RuntimeError(f"Storage delete failed: {result.error}")
            return True
        except Exception as e:
            self._handle_error("delete_image", e)
            raise
    
    @with_retry(max_retries=3, base_delay=1.0, max_delay=10.0)
    def delete_analysis_artifacts(self, session_id: str, image_id: str, 
                                   analysis_type: str = None) -> bool:
        """Delete all analysis artifacts for an image (optionally filtered by type)."""
        try:
            client = self._get_client()
            
            # List files in the analysis directory
            prefix = f"{session_id}/{image_id}/analysis/"
            if analysis_type:
                prefix += f"{analysis_type}/"
            
            files = client.storage.from_(self.bucket_name).list(path=prefix)
            if not files:
                return True
            
            paths = [f"{prefix}{f['name']}" for f in files]
            result = client.storage.from_(self.bucket_name).remove(paths)
            if hasattr(result, 'error') and result.error:
                raise RuntimeError(f"Storage delete failed: {result.error}")
            return True
        except Exception as e:
            self._handle_error("delete_analysis_artifacts", e)
            raise
    
    def _get_content_type(self, filename: str) -> str:
        """Get MIME content type from filename."""
        ext = Path(filename).suffix.lower()
        content_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.tif': 'image/tiff',
            '.tiff': 'image/tiff',
            '.npz': 'application/octet-stream',
            '.json': 'application/json',
        }
        return content_types.get(ext, 'application/octet-stream')
    
    def bucket_exists(self) -> bool:
        """Check if the storage bucket exists."""
        try:
            client = self._get_client()
            buckets = client.storage.list_buckets()
            return any(b.name == self.bucket_name for b in buckets)
        except Exception:
            return False


# Singleton instance
_storage_service: Optional[StorageService] = None


def get_storage_service() -> StorageService:
    """Get the storage service singleton."""
    global _storage_service
    if _storage_service is None:
        _storage_service = StorageService()
    return _storage_service