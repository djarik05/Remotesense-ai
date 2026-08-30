"""Analysis service for managing scientific analysis results."""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from services.supabase_client import get_supabase_admin_client, is_supabase_admin_configured
from core.analysis_result import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
    AnalysisArtifact,
    BandMapping,
    AnalysisParameters,
    AnalysisStatistics,
)

logger = logging.getLogger(__name__)


class AnalysisService:
    """Service for database operations on analysis results."""
    
    def __init__(self):
        self._client = None
    
    def is_available(self) -> bool:
        """Check if the analysis service is available."""
        return is_supabase_admin_configured()
    
    def _get_client(self):
        if self._client is None:
            if not is_supabase_admin_configured():
                raise ValueError("Supabase admin client not configured. Set SUPABASE_SERVICE_ROLE_KEY in .env")
            self._client = get_supabase_admin_client()
        return self._client
    
    def _handle_error(self, operation: str, error: Exception) -> None:
        """Log error without exposing sensitive details."""
        logger.error(f"Analysis service {operation} failed: {type(error).__name__}")
    
    def create_analysis_result(self, result: AnalysisResult) -> AnalysisResult:
        """
        Create a new analysis result record.
        Returns the result with any database-generated fields populated.
        """
        try:
            client = self._get_client()
            data = result.to_dict()
            
            # Convert datetime objects to ISO strings for JSON storage
            for key in ["created_at", "started_at", "completed_at"]:
                if data.get(key) and isinstance(data[key], datetime):
                    data[key] = data[key].isoformat()
            
            db_result = client.table("analysis_results").insert(data).execute()
            
            if not db_result.data:
                raise RuntimeError("Failed to create analysis result")
            
            # Return result with DB-populated fields
            return AnalysisResult.from_dict(db_result.data[0])
        
        except Exception as e:
            self._handle_error("create_analysis_result", e)
            raise
    
    def get_analysis_result(self, result_id: str) -> Optional[AnalysisResult]:
        """Get analysis result by ID."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").select("*").eq("id", result_id).single().execute()
            if result.data:
                return AnalysisResult.from_dict(result.data)
            return None
        except Exception as e:
            self._handle_error("get_analysis_result", e)
            return None
    
    def update_analysis_result(self, result: AnalysisResult) -> AnalysisResult:
        """Update an existing analysis result."""
        try:
            client = self._get_client()
            data = result.to_dict()
            
            # Convert datetime objects to ISO strings
            for key in ["created_at", "started_at", "completed_at"]:
                if data.get(key) and isinstance(data[key], datetime):
                    data[key] = data[key].isoformat()
            
            # Remove ID from update data
            result_id = data.pop("id")
            
            db_result = client.table("analysis_results").update(data).eq("id", result_id).execute()
            
            if not db_result.data:
                raise RuntimeError("Failed to update analysis result")
            
            return AnalysisResult.from_dict(db_result.data[0])
        
        except Exception as e:
            self._handle_error("update_analysis_result", e)
            raise
    
    def get_results_by_session(self, session_id: str, 
                               analysis_type: Optional[AnalysisType] = None,
                               status: Optional[AnalysisStatus] = None) -> List[AnalysisResult]:
        """Get all analysis results for a session, optionally filtered."""
        try:
            client = self._get_client()
            query = client.table("analysis_results").select("*").eq("session_id", session_id)
            
            if analysis_type:
                query = query.eq("analysis_type", analysis_type.value)
            if status:
                query = query.eq("status", status.value)
            
            query = query.order("created_at", desc=True)
            result = query.execute()
            
            return [AnalysisResult.from_dict(r) for r in (result.data or [])]
        
        except Exception as e:
            self._handle_error("get_results_by_session", e)
            return []
    
    def get_results_by_image(self, image_id: str) -> List[AnalysisResult]:
        """Get all analysis results for a specific source image."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").select("*").eq("image_id", image_id).order("created_at", desc=True).execute()
            return [AnalysisResult.from_dict(r) for r in (result.data or [])]
        except Exception as e:
            self._handle_error("get_results_by_image", e)
            return []
    
    def get_latest_result_for_session(self, session_id: str, 
                                       analysis_type: Optional[AnalysisType] = None) -> Optional[AnalysisResult]:
        """Get the most recent analysis result for a session."""
        try:
            client = self._get_client()
            query = client.table("analysis_results").select("*").eq("session_id", session_id)
            
            if analysis_type:
                query = query.eq("analysis_type", analysis_type.value)
            
            query = query.order("created_at", desc=True).limit(1)
            result = query.execute()
            
            if result.data:
                return AnalysisResult.from_dict(result.data[0])
            return None
        
        except Exception as e:
            self._handle_error("get_latest_result_for_session", e)
            return None
    
    def delete_analysis_result(self, result_id: str) -> bool:
        """Delete an analysis result (does not delete storage artifacts)."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").delete().eq("id", result_id).execute()
            return bool(result.data)
        except Exception as e:
            self._handle_error("delete_analysis_result", e)
            return False
    
    def delete_results_by_session(self, session_id: str) -> bool:
        """Delete all analysis results for a session."""
        try:
            client = self._get_client()
            client.table("analysis_results").delete().eq("session_id", session_id).execute()
            return True
        except Exception as e:
            self._handle_error("delete_results_by_session", e)
            return False
    
    def delete_results_by_image(self, image_id: str) -> bool:
        """Delete all analysis results for a specific image."""
        try:
            client = self._get_client()
            client.table("analysis_results").delete().eq("image_id", image_id).execute()
            return True
        except Exception as e:
            self._handle_error("delete_results_by_image", e)
            return False


# Singleton instance
_analysis_service: Optional[AnalysisService] = None


def get_analysis_service() -> AnalysisService:
    """Get the analysis service singleton."""
    global _analysis_service
    if _analysis_service is None:
        _analysis_service = AnalysisService()
    return _analysis_service