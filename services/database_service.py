"""Database service for Supabase operations."""
import logging
from typing import List, Dict, Any, Optional
from uuid import UUID
from datetime import datetime
from services.supabase_client import get_supabase_admin_client, is_supabase_admin_configured

logger = logging.getLogger(__name__)


class DatabaseService:
    """Service for database operations with Supabase."""
    
    def __init__(self):
        self._client = None
    
    def _get_client(self):
        if self._client is None:
            if not is_supabase_admin_configured():
                raise ValueError("Supabase admin client not configured. Set SUPABASE_SERVICE_ROLE_KEY in .env")
            self._client = get_supabase_admin_client()
        return self._client
    
    def _handle_error(self, operation: str, error: Exception) -> None:
        """Log error without exposing sensitive details."""
        logger.error(f"Database {operation} failed: {type(error).__name__}")
        # Don't log the full error as it may contain sensitive data
    
    # Session operations
    def create_session(self, session_name: str = None) -> Dict[str, Any]:
        """Create a new analysis session."""
        try:
            client = self._get_client()
            data = {"session_name": session_name}
            result = client.table("analysis_sessions").insert(data).execute()
            if not result.data:
                raise RuntimeError("Failed to create session")
            return result.data[0]
        except Exception as e:
            self._handle_error("create_session", e)
            raise
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session by ID."""
        try:
            client = self._get_client()
            result = client.table("analysis_sessions").select("*").eq("id", session_id).single().execute()
            return result.data if result.data else None
        except Exception as e:
            self._handle_error("get_session", e)
            return None
    
    def update_session(self, session_id: str, session_name: str = None) -> Dict[str, Any]:
        """Update session."""
        try:
            client = self._get_client()
            data = {"updated_at": datetime.utcnow().isoformat()}
            if session_name:
                data["session_name"] = session_name
            result = client.table("analysis_sessions").update(data).eq("id", session_id).execute()
            if not result.data:
                raise RuntimeError("Failed to update session")
            return result.data[0]
        except Exception as e:
            self._handle_error("update_session", e)
            raise
    
    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent sessions."""
        try:
            client = self._get_client()
            result = client.table("analysis_sessions").select("*").order("created_at", desc=True).limit(limit).execute()
            return result.data if result.data else []
        except Exception as e:
            self._handle_error("list_sessions", e)
            return []
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session (cascades to images and messages)."""
        try:
            client = self._get_client()
            result = client.table("analysis_sessions").delete().eq("id", session_id).execute()
            return bool(result.data)
        except Exception as e:
            self._handle_error("delete_session", e)
            return False
    
    # Image operations
    def create_image_record(self, image_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create an uploaded image record."""
        try:
            client = self._get_client()
            result = client.table("uploaded_images").insert(image_data).execute()
            if not result.data:
                raise RuntimeError("Failed to create image record")
            return result.data[0]
        except Exception as e:
            self._handle_error("create_image_record", e)
            raise
    
    def get_image(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Get image by ID."""
        try:
            client = self._get_client()
            result = client.table("uploaded_images").select("*").eq("id", image_id).single().execute()
            return result.data if result.data else None
        except Exception as e:
            self._handle_error("get_image", e)
            return None
    
    def get_images_by_session(self, session_id: str) -> List[Dict[str, Any]]:
        """Get all images for a session."""
        try:
            client = self._get_client()
            result = client.table("uploaded_images").select("*").eq("session_id", session_id).order("created_at", desc=True).execute()
            return result.data if result.data else []
        except Exception as e:
            self._handle_error("get_images_by_session", e)
            return []
    
    def get_latest_image_for_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get the most recent image for a session."""
        try:
            client = self._get_client()
            result = client.table("uploaded_images").select("*").eq("session_id", session_id).order("created_at", desc=True).limit(1).execute()
            return result.data[0] if result.data else None
        except Exception as e:
            self._handle_error("get_latest_image_for_session", e)
            return None
    
    def update_image(self, image_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Update image record."""
        try:
            client = self._get_client()
            result = client.table("uploaded_images").update(data).eq("id", image_id).execute()
            if not result.data:
                raise RuntimeError("Failed to update image record")
            return result.data[0]
        except Exception as e:
            self._handle_error("update_image", e)
            raise
    
    def delete_image(self, image_id: str) -> bool:
        """Delete an image record."""
        try:
            client = self._get_client()
            result = client.table("uploaded_images").delete().eq("id", image_id).execute()
            return bool(result.data)
        except Exception as e:
            self._handle_error("delete_image", e)
            return False
    
    # Message operations
    def create_message(self, message_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a conversation message."""
        try:
            client = self._get_client()
            result = client.table("conversation_messages").insert(message_data).execute()
            if not result.data:
                raise RuntimeError("Failed to create message")
            return result.data[0]
        except Exception as e:
            self._handle_error("create_message", e)
            raise
    
    def get_messages_by_session(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all messages for a session, ordered by creation time."""
        try:
            client = self._get_client()
            result = client.table("conversation_messages").select("*").eq("session_id", session_id).order("created_at", desc=False).limit(limit).execute()
            return result.data if result.data else []
        except Exception as e:
            self._handle_error("get_messages_by_session", e)
            return []
    
    def get_recent_messages(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent messages for context (most recent first, then reverse)."""
        try:
            client = self._get_client()
            result = client.table("conversation_messages").select("*").eq("session_id", session_id).order("created_at", desc=True).limit(limit).execute()
            messages = result.data if result.data else []
            return list(reversed(messages))  # Return in chronological order
        except Exception as e:
            self._handle_error("get_recent_messages", e)
            return []
    
    def delete_messages_by_session(self, session_id: str) -> bool:
        """Delete all messages for a session."""
        try:
            client = self._get_client()
            result = client.table("conversation_messages").delete().eq("session_id", session_id).execute()
            return True
        except Exception as e:
            self._handle_error("delete_messages_by_session", e)
            return False
    
    # Analysis Result operations
    def create_analysis_result(self, result_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create an analysis result record."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").insert(result_data).execute()
            if not result.data:
                raise RuntimeError("Failed to create analysis result")
            return result.data[0]
        except Exception as e:
            self._handle_error("create_analysis_result", e)
            raise
    
    def get_analysis_result(self, result_id: str) -> Optional[Dict[str, Any]]:
        """Get analysis result by ID."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").select("*").eq("id", result_id).single().execute()
            return result.data if result.data else None
        except Exception as e:
            self._handle_error("get_analysis_result", e)
            return None
    
    def update_analysis_result(self, result_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Update analysis result record."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").update(data).eq("id", result_id).execute()
            if not result.data:
                raise RuntimeError("Failed to update analysis result")
            return result.data[0]
        except Exception as e:
            self._handle_error("update_analysis_result", e)
            raise
    
    def get_analysis_results_by_session(self, session_id: str, 
                                         analysis_type: str = None,
                                         status: str = None) -> List[Dict[str, Any]]:
        """Get all analysis results for a session, optionally filtered."""
        try:
            client = self._get_client()
            query = client.table("analysis_results").select("*").eq("session_id", session_id)
            
            if analysis_type:
                query = query.eq("analysis_type", analysis_type)
            if status:
                query = query.eq("status", status)
            
            query = query.order("created_at", desc=True)
            result = query.execute()
            return result.data if result.data else []
        except Exception as e:
            self._handle_error("get_analysis_results_by_session", e)
            return []
    
    def get_analysis_results_by_image(self, image_id: str) -> List[Dict[str, Any]]:
        """Get all analysis results for a specific source image."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").select("*").eq("image_id", image_id).order("created_at", desc=True).execute()
            return result.data if result.data else []
        except Exception as e:
            self._handle_error("get_analysis_results_by_image", e)
            return []
    
    def get_latest_analysis_result(self, session_id: str, 
                                    analysis_type: str = None) -> Optional[Dict[str, Any]]:
        """Get the most recent analysis result for a session."""
        try:
            client = self._get_client()
            query = client.table("analysis_results").select("*").eq("session_id", session_id)
            
            if analysis_type:
                query = query.eq("analysis_type", analysis_type)
            
            query = query.order("created_at", desc=True).limit(1)
            result = query.execute()
            return result.data[0] if result.data else None
        except Exception as e:
            self._handle_error("get_latest_analysis_result", e)
            return None
    
    def delete_analysis_result(self, result_id: str) -> bool:
        """Delete an analysis result."""
        try:
            client = self._get_client()
            result = client.table("analysis_results").delete().eq("id", result_id).execute()
            return bool(result.data)
        except Exception as e:
            self._handle_error("delete_analysis_result", e)
            return False
    
    def delete_analysis_results_by_session(self, session_id: str) -> bool:
        """Delete all analysis results for a session."""
        try:
            client = self._get_client()
            client.table("analysis_results").delete().eq("session_id", session_id).execute()
            return True
        except Exception as e:
            self._handle_error("delete_analysis_results_by_session", e)
            return False


# Singleton instance
_database_service: Optional[DatabaseService] = None


def get_database_service() -> DatabaseService:
    """Get the database service singleton."""
    global _database_service
    if _database_service is None:
        _database_service = DatabaseService()
    return _database_service