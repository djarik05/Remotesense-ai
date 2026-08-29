"""Supabase client initialization and configuration."""
from typing import Optional
from supabase import create_client, Client
from config import config


_supabase_client: Optional[Client] = None
_supabase_admin_client: Optional[Client] = None


def get_supabase_client() -> Client:
    """Get or create the Supabase client (anon key for frontend operations)."""
    global _supabase_client
    if _supabase_client is None:
        if not config.SUPABASE_URL or not config.SUPABASE_ANON_KEY:
            raise ValueError("SUPABASE_URL and SUPABASE_ANON_KEY must be configured in .env")
        _supabase_client = create_client(config.SUPABASE_URL, config.SUPABASE_ANON_KEY)
    return _supabase_client


def get_supabase_admin_client() -> Client:
    """Get or create the Supabase admin client (service role key for backend operations)."""
    global _supabase_admin_client
    if _supabase_admin_client is None:
        if not config.SUPABASE_URL or not config.SUPABASE_SERVICE_ROLE_KEY:
            raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be configured in .env")
        _supabase_admin_client = create_client(config.SUPABASE_URL, config.SUPABASE_SERVICE_ROLE_KEY)
    return _supabase_admin_client


def is_supabase_configured() -> bool:
    """Check if Supabase is properly configured."""
    return bool(config.SUPABASE_URL and config.SUPABASE_ANON_KEY)


def is_supabase_admin_configured() -> bool:
    """Check if Supabase admin (service role) is configured."""
    return bool(config.SUPABASE_URL and config.SUPABASE_SERVICE_ROLE_KEY)