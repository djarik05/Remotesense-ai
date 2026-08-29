-- RemoteSense AI - Phase 3 Graph Memory Schema
-- Run this in Supabase SQL Editor to create the required tables for Graph Memory

-- Enable UUID extension (already enabled in 001, but safe to include)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Graph Nodes table
-- Represents entities in the analytical knowledge graph
CREATE TABLE graph_nodes (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    node_type TEXT NOT NULL,  -- 'session', 'image', 'analysis', 'result', 'artifact', 'observation', 'geographic_reference', 'band', 'sensor', 'conversation_message'
    entity_id UUID NOT NULL,  -- References the actual entity in the primary tables (e.g., analysis_results.id, uploaded_images.id)
    entity_type TEXT NOT NULL,  -- The table name this node references (e.g., 'analysis_results', 'uploaded_images')
    properties JSONB DEFAULT '{}',  -- Flexible properties for node-specific data
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Ensure uniqueness of entity reference
    UNIQUE(entity_type, entity_id)
);

-- Graph Edges table
-- Represents relationships between entities
CREATE TABLE graph_edges (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    source_node_id UUID NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
    target_node_id UUID NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
    edge_type TEXT NOT NULL,  -- 'contains', 'has', 'generated', 'processed_by', 'generated', 'explained_by', 'references', 'belongs_to'
    properties JSONB DEFAULT '{}',  -- Edge-specific metadata (e.g., confidence, timestamps, provenance)
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Prevent duplicate edges of same type between same nodes
    UNIQUE(source_node_id, target_node_id, edge_type)
);

-- Graph Memory Sessions table
-- Tracks which sessions have graph memory initialized
CREATE TABLE graph_memory_sessions (
    session_id UUID PRIMARY KEY REFERENCES analysis_sessions(id) ON DELETE CASCADE,
    initialized_at TIMESTAMPTZ DEFAULT NOW(),
    last_synced_at TIMESTAMPTZ DEFAULT NOW(),
    node_count INTEGER DEFAULT 0,
    edge_count INTEGER DEFAULT 0
);

-- Indexes for performance
CREATE INDEX idx_graph_nodes_entity ON graph_nodes(entity_type, entity_id);
CREATE INDEX idx_graph_nodes_type ON graph_nodes(node_type);
CREATE INDEX idx_graph_edges_source ON graph_edges(source_node_id);
CREATE INDEX idx_graph_edges_target ON graph_edges(target_node_id);
CREATE INDEX idx_graph_edges_type ON graph_edges(edge_type);
CREATE INDEX idx_graph_edges_source_type ON graph_edges(source_node_id, edge_type);
CREATE INDEX idx_graph_edges_target_type ON graph_edges(target_node_id, edge_type);
CREATE INDEX idx_graph_memory_sessions_synced ON graph_memory_sessions(last_synced_at);

-- Enable Row Level Security (RLS)
ALTER TABLE graph_nodes ENABLE ROW LEVEL SECURITY;
ALTER TABLE graph_edges ENABLE ROW LEVEL SECURITY;
ALTER TABLE graph_memory_sessions ENABLE ROW LEVEL SECURITY;

-- RLS Policies
-- Service role key bypasses RLS entirely, so these policies only affect anon key and authenticated users
-- Current architecture uses service role for all database operations
-- Anon key is only used for Storage public URLs (if bucket is public)

-- No policies for anon key = no access via anon key (secure default)
-- When authentication is added, add policies like:
-- CREATE POLICY "Users can manage own graph nodes" ON graph_nodes
--     FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);
-- CREATE POLICY "Users can manage own graph edges" ON graph_edges
--     FOR ALL USING (auth.uid() = user_id) WITH CHECK (auth.uid() = user_id);

-- Function to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Triggers for updated_at
CREATE TRIGGER update_graph_nodes_updated_at BEFORE UPDATE ON graph_nodes
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_graph_edges_updated_at BEFORE UPDATE ON graph_edges
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Function to update graph_memory_sessions counts
CREATE OR REPLACE FUNCTION update_graph_memory_counts()
RETURNS TRIGGER AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        UPDATE graph_memory_sessions 
        SET node_count = node_count + 1, last_synced_at = NOW()
        WHERE session_id = NEW.session_id;
    ELSIF TG_OP = 'DELETE' THEN
        UPDATE graph_memory_sessions 
        SET node_count = node_count - 1, last_synced_at = NOW()
        WHERE session_id = OLD.session_id;
    END IF;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- We'll need to add session_id to graph_nodes for the trigger to work
-- Let's add it via a separate migration if needed, or handle in application code

-- Note: For the prototype, we'll manage counts in application code
-- The trigger approach requires session_id on graph_nodes which we don't have in this schema
-- We'll handle counts in the application layer instead