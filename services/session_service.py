"""Session management service combining database and storage operations."""
import uuid
import time
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone
import numpy as np

from services.database_service import get_database_service
from services.storage_service import get_storage_service
from services.analysis_service import get_analysis_service
from services.supabase_client import is_supabase_configured, is_supabase_admin_configured
from core import MetadataParser
from core.analysis_result import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
    AnalysisArtifact,
    BandMapping,
    AnalysisParameters,
    AnalysisStatistics,
)
from core.spectral_bands import DatasetSpectralProfile, build_spectral_profile_from_metadata


class SessionService:
    """Service for managing analysis sessions with persistence."""
    
    def __init__(self):
        self.db = get_database_service()
        self.storage = get_storage_service()
        self.analysis_service = get_analysis_service()
        self.parser = MetadataParser()
    
    def is_available(self) -> bool:
        """Check if the session service is available."""
        return is_supabase_configured() and is_supabase_admin_configured()
    
    def is_persistence_available(self) -> bool:
        """Check if Supabase persistence is configured and available."""
        return self.is_available()
    
    def create_session(self, session_name: str = None) -> Dict[str, Any]:
        """Create a new analysis session."""
        if not self.is_persistence_available():
            raise RuntimeError("Supabase persistence not configured")
        return self.db.create_session(session_name)
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session by ID."""
        if not self.is_persistence_available():
            return None
        return self.db.get_session(session_id)
    
    def upload_and_store_image(
        self, 
        session_id: str, 
        file_data: bytes, 
        filename: str,
        temp_path: str = None
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        """
        Upload image to storage, extract metadata, store in database.
        Returns (image_record, image_data, preview_image)
        """
        if not self.is_persistence_available():
            raise RuntimeError("Supabase persistence not configured")
        
        # Upload to Supabase Storage
        storage_path, image_id = self.storage.upload_image(session_id, file_data, filename)
        
        # Extract metadata from temp file (if provided) or create temp file
        if temp_path:
            metadata = self.parser.parse(temp_path)
            image_data, _ = self.parser.read_image_data(temp_path)
            preview = self.parser.get_rgb_preview(temp_path)
        else:
            # Create temp file for metadata extraction
            import tempfile
            from pathlib import Path
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
                tmp.write(file_data)
                temp_path = tmp.name
            
            try:
                metadata = self.parser.parse(temp_path)
                image_data, _ = self.parser.read_image_data(temp_path)
                preview = self.parser.get_rgb_preview(temp_path)
            finally:
                import os
                try:
                    os.unlink(temp_path)
                except:
                    pass
        
        # Prepare image record for database
        res = metadata.get("resolution")
        if isinstance(res, dict):
            resolution_x = res.get("x")
            resolution_y = res.get("y")
            resolution_unit = res.get("unit")
        else:
            resolution_x = resolution_y = resolution_unit = None
        
        image_record_data = {
            "session_id": session_id,
            "original_filename": filename,
            "storage_path": storage_path,
            "file_type": metadata.get("format", "Unknown"),
            "file_size_bytes": len(file_data),
            "width": metadata.get("width"),
            "height": metadata.get("height"),
            "band_count": metadata.get("band_count"),
            "crs": metadata.get("crs"),
            "bounds": metadata.get("bounds"),
            "resolution_x": resolution_x,
            "resolution_y": resolution_y,
            "resolution_unit": resolution_unit,
            "dtype": metadata.get("dtype"),
            "nodata_value": str(metadata.get("nodata")) if metadata.get("nodata") is not None else None,
            "acquisition_date": metadata.get("acquisition_date"),
            "driver": metadata.get("driver"),
            "is_georeferenced": metadata.get("is_georeferenced", False),
            "bands_metadata": metadata.get("bands") if isinstance(metadata.get("bands"), list) else None,
            "tags_metadata": metadata.get("tags") if isinstance(metadata.get("tags"), dict) else None,
        }
        
        # Remove None values for cleaner database
        image_record_data = {k: v for k, v in image_record_data.items() if v is not None}
        
        # Store in database
        image_record = self.db.create_image_record(image_record_data)
        
        return image_record, image_data, preview
    
    def get_session_image(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get the current active image for a session (latest by default)."""
        if not self.is_persistence_available():
            return None
        return self.db.get_latest_image_for_session(session_id)
    
    def get_session_images(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all images for a session."""
        if not self.is_persistence_available():
            return []
        return self.db.get_images_by_session(session_id)
    
    def get_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific image by ID."""
        if not self.is_persistence_available():
            return None
        return self.db.get_image(image_id)
    
    def set_active_image(self, session_id: str, image_id: str) -> bool:
        """Set the active image for a session by updating its timestamp."""
        if not self.is_persistence_available():
            return False
        try:
            # Update the image's updated_at to make it the "latest"
            from datetime import datetime
            self.db.update_image(image_id, {"updated_at": datetime.utcnow().isoformat()})
            return True
        except Exception:
            return False
    
    def delete_image(self, image_id: str) -> bool:
        """Delete a specific image and its analysis results."""
        if not self.is_persistence_available():
            return False
        try:
            # Get image record first
            image_record = self.db.get_image(image_id)
            if not image_record:
                return False
            
            # Delete from storage
            try:
                self.storage.delete_image(image_record["storage_path"])
            except Exception:
                pass
            
            # Delete analysis results for this image
            self.analysis_service.delete_results_by_image(image_id)
            
            # Delete from database
            return self.db.delete_image(image_id)
        except Exception:
            return False
    
    def load_image_from_storage(self, storage_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Download image from storage and return image_data and preview."""
        file_data = self.storage.download_image(storage_path)
        
        import tempfile
        from pathlib import Path
        suffix = Path(storage_path).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_data)
            temp_path = tmp.name
        
        try:
            image_data, _ = self.parser.read_image_data(temp_path)
            preview = self.parser.get_rgb_preview(temp_path)
            return image_data, preview
        finally:
            import os
            try:
                os.unlink(temp_path)
            except:
                pass
    
    def add_user_message(
        self, 
        session_id: str, 
        content: str, 
        image_id: str = None,
        intent_type: str = None
    ) -> Dict[str, Any]:
        """Add a user message to the conversation."""
        if not self.is_persistence_available():
            raise RuntimeError("Supabase persistence not configured")
        
        message_data = {
            "session_id": session_id,
            "image_id": image_id,
            "role": "user",
            "content": content,
            "intent_type": intent_type,
        }
        return self.db.create_message(message_data)
    
    def add_assistant_message(
        self, 
        session_id: str, 
        content: str, 
        image_id: str = None,
        intent_type: str = None,
        tool_message: str = None
    ) -> Dict[str, Any]:
        """Add an assistant message to the conversation."""
        if not self.is_persistence_available():
            raise RuntimeError("Supabase persistence not configured")
        
        message_data = {
            "session_id": session_id,
            "image_id": image_id,
            "role": "assistant",
            "content": content,
            "intent_type": intent_type,
            "tool_message": tool_message,
        }
        return self.db.create_message(message_data)
    
    def get_conversation_history(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get conversation history for VLM context."""
        if not self.is_persistence_available():
            return []
        return self.db.get_recent_messages(session_id, limit)
    
    def get_all_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all messages for display."""
        if not self.is_persistence_available():
            return []
        return self.db.get_messages_by_session(session_id)
    
    def reset_session(self, session_id: str) -> bool:
        """Clear all images and messages for a session (for new analysis)."""
        if not self.is_persistence_available():
            return False
        
        # Get images to delete from storage
        images = self.db.get_images_by_session(session_id)
        for img in images:
            try:
                self.storage.delete_image(img["storage_path"])
            except Exception:
                pass  # Log error but continue
        
        # Delete analysis results
        self.db.delete_analysis_results_by_session(session_id)
        
        # Delete from database (cascades to messages)
        self.db.delete_session(session_id)
        return True
    
    def list_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent sessions."""
        if not self.is_persistence_available():
            return []
        return self.db.list_sessions(limit)
    
    # Analysis result methods
    def save_analysis_result(self, result: AnalysisResult) -> AnalysisResult:
        """Save an analysis result to database."""
        if not self.is_persistence_available():
            raise RuntimeError("Supabase persistence not configured")
        return self.analysis_service.create_analysis_result(result)
    
    def get_analysis_result(self, result_id: str) -> Optional[AnalysisResult]:
        """Get analysis result by ID."""
        if not self.is_persistence_available():
            return None
        return self.analysis_service.get_analysis_result(result_id)
    
    def get_analysis_results_by_session(self, session_id: str,
                                         analysis_type: str = None,
                                         status: str = None) -> List[AnalysisResult]:
        """Get all analysis results for a session."""
        if not self.is_persistence_available():
            return []
        return self.analysis_service.get_results_by_session(session_id, analysis_type, status)
    
    def get_analysis_results_by_image(self, image_id: str) -> List[AnalysisResult]:
        """Get all analysis results for an image."""
        if not self.is_persistence_available():
            return []
        return self.analysis_service.get_results_by_image(image_id)
    
    def get_latest_analysis_result(self, session_id: str,
                                    analysis_type: str = None) -> Optional[AnalysisResult]:
        """Get the most recent analysis result for a session."""
        if not self.is_persistence_available():
            return None
        return self.analysis_service.get_latest_result_for_session(session_id, analysis_type)
    
    def build_spectral_profile(self, metadata: Dict[str, Any]) -> DatasetSpectralProfile:
        """Build a structured spectral profile from image metadata."""
        return build_spectral_profile_from_metadata(metadata)
    
    def execute_and_persist_analysis(self,
                                      session_id: str,
                                      image_id: str,
                                      image_data: np.ndarray,
                                      metadata: Dict[str, Any],
                                      analysis_type: AnalysisType,
                                      tool_name: str,
                                      tool_execute_fn,
                                      parameters: AnalysisParameters = None,
                                      min_band_confidence: float = 0.5) -> AnalysisResult:
        """
        Execute an analysis tool and persist the result with full provenance.
        
        Args:
            session_id: Session ID
            image_id: Source image ID
            image_data: Image data array
            metadata: Image metadata
            analysis_type: Type of analysis
            tool_name: Name of the tool (e.g., "ndvi", "ndwi")
            tool_execute_fn: Function that executes the tool and returns (result_dict, band_mapping)
            parameters: Analysis parameters
            min_band_confidence: Minimum confidence for band identification
            
        Returns:
            AnalysisResult with full provenance
        """
        if not self.is_persistence_available():
            raise RuntimeError("Supabase persistence not configured")
        
        # Build spectral profile
        spectral_profile = self.build_spectral_profile(metadata)
        
        # Determine required roles based on analysis type
        required_roles_map = {
            AnalysisType.NDVI: ["red", "nir"],
            AnalysisType.NDWI: ["green", "nir"],
            AnalysisType.MNDWI: ["green", "swir1"],
            AnalysisType.EVI: ["red", "nir", "blue"],
            AnalysisType.SAVI: ["red", "nir"],
            AnalysisType.VARI: ["red", "green", "blue"],
        }
        required_roles = required_roles_map.get(analysis_type, [])
        
        # Check band availability
        from core.spectral_bands import create_analysis_band_mapping, SpectralRole
        role_enums = [SpectralRole(r) for r in required_roles]
        band_mapping_result = create_analysis_band_mapping(spectral_profile, role_enums, min_band_confidence)
        
        # Create initial result record
        result = AnalysisResult(
            session_id=session_id,
            image_id=image_id,
            analysis_type=analysis_type,
            index_type=analysis_type.value.upper(),
            status=AnalysisStatus.PENDING,
            parameters=parameters or AnalysisParameters(),
            tool_name=tool_name,
        )
        
        # Populate band mapping from spectral profile
        for role_name, mapping_info in band_mapping_result["mapping"].items():
            result.source_band_mapping.append(BandMapping(
                role=role_name,
                band_index=mapping_info["band_index"],
                band_name=mapping_info["band_name"],
                wavelength_center_nm=mapping_info.get("wavelength_center_nm"),
                confidence=mapping_info["confidence"],
                source=mapping_info["source"],
            ))
        
        # Check if we can proceed
        if not band_mapping_result["can_proceed"]:
            missing = band_mapping_result["missing_bands"]
            result.mark_failed(
                f"Required spectral bands not available: {', '.join(missing)}",
                f"Band mapping confidence threshold: {min_band_confidence}. Available bands: {[b.name for b in spectral_profile.bands]}"
            )
            return self.save_analysis_result(result)
        
        # Mark as running
        result.mark_started()
        self.save_analysis_result(result)
        
        try:
            # Execute the tool
            start_time = time.time()
            tool_result, computed_band_mapping = tool_execute_fn(image_data, metadata, parameters)
            processing_time_ms = int((time.time() - start_time) * 1000)
            
            # Update result with computation output
            result.status = AnalysisStatus.COMPLETED
            result.completed_at = datetime.now(timezone.utc)
            result.processing_time_ms = processing_time_ms
            
            # Update band mapping with actual computed indices
            if computed_band_mapping:
                result.source_band_mapping = []
                for role_name, mapping_info in computed_band_mapping.items():
                    result.source_band_mapping.append(BandMapping(
                        role=role_name,
                        band_index=mapping_info.get("band_index", 0),
                        band_name=mapping_info.get("band_name", ""),
                        wavelength_center_nm=mapping_info.get("wavelength_center_nm"),
                        confidence=mapping_info.get("confidence", 1.0),
                        source=mapping_info.get("source", "computed"),
                    ))
            
            # Extract statistics
            if "statistics" in tool_result:
                stats_data = tool_result["statistics"]
                result.statistics = AnalysisStatistics(
                    min=stats_data.get("min"),
                    max=stats_data.get("max"),
                    mean=stats_data.get("mean"),
                    median=stats_data.get("median"),
                    std=stats_data.get("std"),
                    p25=stats_data.get("p25"),
                    p75=stats_data.get("p75"),
                    valid_pixel_count=stats_data.get("valid_pixel_count", 0),
                    total_pixels=stats_data.get("total_pixels", 0),
                    nodata_pixel_count=stats_data.get("nodata_pixel_count", 0),
                    coverage_percentage=stats_data.get("coverage_percentage", 0.0),
                    vegetation_percentage=stats_data.get("vegetation_percentage"),
                    water_percentage=stats_data.get("water_percentage"),
                    bare_percentage=stats_data.get("bare_percentage"),
                    built_up_percentage=stats_data.get("built_up_percentage"),
                    snow_ice_percentage=stats_data.get("snow_ice_percentage"),
                )
            
            # Upload artifacts to storage
            artifacts = []
            
            # Upload raster output if available
            raster_key = f"{analysis_type.value}_data"
            if raster_key in tool_result:
                import tempfile
                import rasterio
                from rasterio.transform import from_bounds
                
                raster_data = tool_result[raster_key]
                if raster_data is not None and not np.all(np.isnan(raster_data)):
                    # Save as GeoTIFF
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as tmp:
                        try:
                            # Get transform from metadata
                            transform = metadata.get("transform")
                            crs = metadata.get("crs")
                            
                            height, width = raster_data.shape
                            with rasterio.open(
                                tmp.name,
                                'w',
                                driver='GTiff',
                                height=height,
                                width=width,
                                count=1,
                                dtype=rasterio.float32,
                                crs=crs,
                                transform=transform,
                                compress='lzw',
                            ) as dst:
                                dst.write(raster_data.astype(np.float32), 1)
                            
                            with open(tmp.name, 'rb') as f:
                                raster_bytes = f.read()
                            
                            storage_path = self.storage.upload_analysis_raster(
                                session_id, image_id, analysis_type.value, raster_bytes, ".tif"
                            )
                            
                            artifacts.append(AnalysisArtifact(
                                storage_path=storage_path,
                                artifact_type="raster",
                                format="geotiff",
                                description=f"{analysis_type.value.upper()} computation result",
                                size_bytes=len(raster_bytes),
                                width=width,
                                height=height,
                                crs=crs,
                                bounds=metadata.get("bounds"),
                                transform=transform,
                            ))
                        finally:
                            import os
                            try:
                                os.unlink(tmp.name)
                            except:
                                pass
            
            # Upload visualization from tool result (tool creates appropriate colormap)
            viz_key = f"{analysis_type.value}_visualization"
            if viz_key in tool_result:
                viz_data = tool_result[viz_key]
                if viz_data is not None:
                    # Tool already created visualization with appropriate colormap
                    # Just encode and upload
                    import io
                    from PIL import Image
                    
                    # Ensure viz_data is uint8 RGB
                    if viz_data.dtype != np.uint8:
                        from visualization import normalize_for_display
                        viz_normalized = normalize_for_display(viz_data)
                        viz_uint8 = (viz_normalized * 255).astype(np.uint8)
                    else:
                        viz_uint8 = viz_data
                    
                    pil_img = Image.fromarray(viz_uint8)
                    buf = io.BytesIO()
                    pil_img.save(buf, format='PNG')
                    viz_bytes = buf.getvalue()
                    
                    storage_path = self.storage.upload_analysis_visualization(
                        session_id, image_id, analysis_type.value, viz_bytes, ".png"
                    )
                    
                    artifacts.append(AnalysisArtifact(
                        storage_path=storage_path,
                        artifact_type="visualization",
                        format="png",
                        description=f"{analysis_type.value.upper()} visualization",
                        size_bytes=len(viz_bytes),
                        width=viz_uint8.shape[1],
                        height=viz_uint8.shape[0],
                    ))
            
            result.artifacts = artifacts
            
            # Save final result
            return self.save_analysis_result(result)
            
        except Exception as e:
            result.mark_failed(str(e), f"Tool execution error: {type(e).__name__}")
            return self.save_analysis_result(result)


# Singleton instance
_session_service: Optional[SessionService] = None


def get_session_service() -> SessionService:
    """Get the session service singleton."""
    global _session_service
    if _session_service is None:
        _session_service = SessionService()
    return _session_service