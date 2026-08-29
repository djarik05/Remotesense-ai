"""Tests for Supabase services (mocked)."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Test database service with mocked Supabase client
class TestDatabaseService:
    """Tests for database service."""
    
    def test_create_session(self):
        with patch('services.database_service.get_supabase_admin_client') as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client
            
            mock_result = Mock()
            mock_result.data = [{"id": "test-session-id", "session_name": "Test", "created_at": datetime.now().isoformat()}]
            mock_client.table.return_value.insert.return_value.execute.return_value = mock_result
            
            from services.database_service import DatabaseService
            service = DatabaseService()
            # Bypass the config check
            service._client = mock_client
            
            result = service.create_session("Test")
            assert result["id"] == "test-session-id"
            assert result["session_name"] == "Test"
    
    def test_get_session(self):
        with patch('services.database_service.get_supabase_admin_client') as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client
            
            mock_result = Mock()
            mock_result.data = {"id": "test-session-id", "session_name": "Test"}
            mock_client.table.return_value.select.return_value.eq.return_value.single.return_value.execute.return_value = mock_result
            
            from services.database_service import DatabaseService
            service = DatabaseService()
            service._client = mock_client
            
            result = service.get_session("test-session-id")
            assert result["id"] == "test-session-id"
    
    def test_create_image_record(self):
        with patch('services.database_service.get_supabase_admin_client') as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client
            
            mock_result = Mock()
            mock_result.data = [{"id": "test-image-id", "original_filename": "test.jpg"}]
            mock_client.table.return_value.insert.return_value.execute.return_value = mock_result
            
            from services.database_service import DatabaseService
            service = DatabaseService()
            service._client = mock_client
            
            image_data = {"session_id": "test-session", "original_filename": "test.jpg"}
            result = service.create_image_record(image_data)
            assert result["id"] == "test-image-id"
    
    def test_create_message(self):
        with patch('services.database_service.get_supabase_admin_client') as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client
            
            mock_result = Mock()
            mock_result.data = [{"id": "test-msg-id", "content": "Hello"}]
            mock_client.table.return_value.insert.return_value.execute.return_value = mock_result
            
            from services.database_service import DatabaseService
            service = DatabaseService()
            service._client = mock_client
            
            msg_data = {"session_id": "test-session", "role": "user", "content": "Hello"}
            result = service.create_message(msg_data)
            assert result["id"] == "test-msg-id"
    
    def test_error_handling(self):
        with patch('services.database_service.get_supabase_admin_client') as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client
            
            mock_client.table.return_value.insert.return_value.execute.side_effect = Exception("DB Error")
            
            from services.database_service import DatabaseService
            service = DatabaseService()
            service._client = mock_client
            
            with pytest.raises(Exception):
                service.create_session("Test")


class TestStorageService:
    """Tests for storage service."""
    
    def test_upload_image(self):
        with patch('services.storage_service.get_supabase_admin_client') as mock_get_client:
            mock_client = Mock()
            mock_get_client.return_value = mock_client
            
            mock_storage = Mock()
            mock_client.storage.from_.return_value = mock_storage
            
            mock_result = Mock()
            mock_result.error = None
            mock_storage.upload.return_value = mock_result
            
            from services.storage_service import StorageService
            service = StorageService()
            service._client = mock_client
            
            storage_path, image_id = service.upload_image("test-session", b"fake image data", "test.jpg")
            assert "test-session" in storage_path
            assert image_id is not None
    
    def test_generate_storage_path(self):
        from services.storage_service import StorageService
        service = StorageService()
        
        path, image_id = service._generate_storage_path("session-123", "test.tif")
        assert path.startswith("session-123/")
        assert path.endswith(".tif")
        assert image_id is not None
    
    def test_get_content_type(self):
        from services.storage_service import StorageService
        service = StorageService()
        
        assert service._get_content_type("test.jpg") == "image/jpeg"
        assert service._get_content_type("test.jpeg") == "image/jpeg"
        assert service._get_content_type("test.png") == "image/png"
        assert service._get_content_type("test.tif") == "image/tiff"
        assert service._get_content_type("test.tiff") == "image/tiff"
        assert service._get_content_type("test.xyz") == "application/octet-stream"


class TestSessionService:
    """Tests for session service."""
    
    def test_is_persistence_available_false(self):
        with patch('services.session_service.is_supabase_configured', return_value=False):
            with patch('services.session_service.is_supabase_admin_configured', return_value=False):
                from services.session_service import SessionService
                service = SessionService()
                assert service.is_persistence_available() is False
    
    def test_is_persistence_available_true(self):
        with patch('services.session_service.is_supabase_configured', return_value=True):
            with patch('services.session_service.is_supabase_admin_configured', return_value=True):
                from services.session_service import SessionService
                service = SessionService()
                assert service.is_persistence_available() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])