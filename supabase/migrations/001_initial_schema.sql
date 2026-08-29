-- RemoteSense AI - Phase 1A Database Schema
-- Run this in Supabase SQL Editor to create the required tables

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Analysis Sessions table
CREATE TABLE analysis_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_name TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Uploaded Images table
CREATE TABLE uploaded_images (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    original_filename TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    width INTEGER,
    height INTEGER,
    band_count INTEGER,
    crs TEXT,
    bounds TEXT,
    resolution_x NUMERIC,
    resolution_y NUMERIC,
    resolution_unit TEXT,
    dtype TEXT,
    nodata_value TEXT,
    acquisition_date TEXT,
    driver TEXT,
    is_georeferenced BOOLEAN DEFAULT FALSE,
    bands_metadata JSONB,
    tags_metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Conversation Messages table
CREATE TABLE conversation_messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    image_id UUID REFERENCES uploaded_images(id) ON DELETE SET NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    intent_type TEXT,
    tool_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Analysis Results table (Phase 2)
CREATE TABLE analysis_results (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID NOT NULL REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    image_id UUID NOT NULL REFERENCES uploaded_images(id) ON DELETE CASCADE,
    analysis_type TEXT NOT NULL,  -- e.g., 'ndvi', 'ndwi'
    parameters JSONB DEFAULT '{}',
    statistics JSONB,
    artifact_path TEXT,  -- Supabase Storage path for result raster
    band_mapping JSONB,  -- Which bands were used for calculation
    index_type TEXT,     -- e.g., 'NDVI', 'NDWI', 'MNDWI'
    status TEXT DEFAULT 'completed',  -- 'completed', 'failed', 'processing'
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes for performance
CREATE INDEX idx_uploaded_images_session_id ON uploaded_images(session_id);
CREATE INDEX idx_conversation_messages_session_id ON conversation_messages(session_id);
CREATE INDEX idx_conversation_messages_image_id ON conversation_messages(image_id);
CREATE INDEX idx_conversation_messages_created_at ON conversation_messages(created_at);
CREATE INDEX idx_analysis_results_session_id ON analysis_results(session_id);
CREATE INDEX idx_analysis_results_image_id ON analysis_results(image_id);
CREATE INDEX idx_analysis_results_analysis_type ON analysis_results(analysis_type);
CREATE INDEX idx_analysis_results_created_at ON analysis_results(created_at);

-- Enable Row Level Security (RLS)
ALTER TABLE analysis_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE uploaded_images ENABLE ROW LEVEL SECURITY;
ALTER TABLE conversation_messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE analysis_results ENABLE ROW LEVEL SECURITY;

-- RLS Policies
-- Service role key bypasses RLS entirely, so these policies only affect anon key and authenticated users
-- Current architecture uses service role for all database operations
-- Anon key is only used for Storage public URLs (if bucket is public)

-- No policies for anon key = no access via anon key (secure default)
-- When authentication is added, add policies like:
-- CREATE POLICY "Users can manage own sessions" ON analysis_sessions
--     FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

-- Storage bucket for satellite images
-- Run this in Supabase Storage or via dashboard:
-- INSERT INTO storage.buckets (id, name, public) VALUES ('satellite-images', 'satellite-images', true);
-- Note: The bucket creation is typically done via Supabase Dashboard or CLI