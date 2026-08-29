# RemoteSense AI

**Interactive Vision-Language Assistant for Satellite Imagery**

RemoteSense AI is a conversational satellite-image assistant that allows users to upload satellite imagery, ask questions about the image in natural language, and receive context-aware AI explanations based on the visual content of the uploaded imagery.

## Features

- **Natural Language Interaction**: Ask questions about satellite images in plain English
- **Multi-format Support**: JPG, PNG, GeoTIFF support with metadata extraction
- **Context-Aware Conversation**: Follow-up questions maintain context from previous exchanges
- **Interactive Visualization**: View original, overlay, mask-only, and side-by-side comparisons
- **Metadata Display**: Comprehensive geospatial metadata extraction and display
- **Scientific Integrity**: Clear distinction between visual interpretation and quantitative measurement
- **Persistent Storage (Phase 1A)**: Supabase Database + Storage for sessions, images, and conversations
- **Deterministic Scientific Analysis (Phase 2 Foundation)**: NDVI, NDWI, MNDWI with full provenance tracking
- **Spectral Band Intelligence**: Structured metadata for band identification and analysis capability checking
- **Graph Memory (Phase 3)**: Analytical knowledge graph for session context and historical retrieval
- **MCP Tool Registry (Phase 3)**: Model Context Protocol server with 5 authorized tools
- **Secure Tool Authorization**: Session/user isolation, input validation, no arbitrary access

## Architecture

```
remotesense-ai/
├── app.py                      # Streamlit application entry point
├── config.py                   # Global configurations
├── requirements.txt            # Dependencies
├── .env.example                # Environment variable template
├── supabase/
│   └── migrations/
│       └── 001_initial_schema.sql  # Database schema (includes analysis_results)
├── core/
│   ├── metadata_parser.py      # Spatial metadata extraction (GeoTIFF/RGB)
│   ├── orchestrator.py         # Intent recognition, routing, context memory
│   ├── vlm_engine.py           # Vision-Language Model inference wrapper
│   ├── spectral_bands.py       # Spectral band metadata model (Phase 2)
│   └── analysis_result.py      # Analysis result data model (Phase 2)
├── services/
│   ├── supabase_client.py      # Supabase client initialization
│   ├── database_service.py     # Database operations (sessions, images, messages, analysis_results)
│   ├── storage_service.py      # Storage operations (images + analysis artifacts)
│   ├── session_service.py      # High-level session management + analysis execution
│   └── analysis_service.py     # Analysis result persistence (Phase 2)
├── tools/
│   ├── base_tool.py            # Abstract Base Classes for analysis tools (legacy + Phase 2)
│   ├── ndvi_tool.py            # NDVI calculation tool (legacy + Phase 2)
│   └── ndwi_tool.py            # NDWI/MNDWI calculation tool (legacy + Phase 2)
├── visualization/
│   ├── overlays.py             # Mask overlays, side-by-side renders
│   └── charts.py               # Distribution charts, statistics, metric cards
└── data/sample_data/           # Sample data for demos
```

## Installation

1. **Clone and navigate to the project:**
   ```bash
   cd remotesense-ai
   ```

2. **Create virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your VLM_API_KEY (required for real AI)
   # For Phase 1A/2 persistence, also add Supabase credentials
   ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## Supabase Setup (Phase 1A/2 - Persistent Storage)

Phase 1A adds persistent storage using Supabase. Phase 2 extends this with analysis result storage.

### 1. Create a Supabase Project
- Go to [https://app.supabase.com](https://app.supabase.com)
- Create a new project
- Note your Project URL and API keys from Settings → API

### 2. Run Database Migrations
In the Supabase SQL Editor, run the migration:
```sql
-- Copy contents of supabase/migrations/001_initial_schema.sql
-- This creates: analysis_sessions, uploaded_images, conversation_messages, analysis_results tables
-- Enables Row Level Security with permissive policies for development
```

### 3. Create Storage Bucket
In Supabase Dashboard → Storage:
- Create a new bucket named `satellite-images` (or your custom name)
- Set it to **Public** (for image preview URLs)
- Or run via SQL:
  ```sql
  INSERT INTO storage.buckets (id, name, public) VALUES ('satellite-images', 'satellite-images', true);
  ```

### 4. Configure Environment Variables
Edit `.env` with your Supabase credentials:
```env
# Supabase Configuration
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=your_supabase_anon_key_here
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key_here
SUPABASE_STORAGE_BUCKET=satellite-images
```

**Security Notes:**
- `SUPABASE_ANON_KEY` - Safe for client-side (used for read operations)
- `SUPABASE_SERVICE_ROLE_KEY` - **Keep secret!** Server-side only (bypasses RLS)
- Never commit real credentials to version control

### 5. Verify Persistence
Start the app and check the sidebar:
- ✅ **Database Connected** = Supabase persistence active
- ⚠️ **Database Not Configured** = Running in-memory only (Phase 1 behavior)

Without Supabase configured, the app works exactly as Phase 1 (in-memory sessions).

## Configuration

| Variable | Description | Required |
|----------|-------------|----------|
| `VLM_PROVIDER` | VLM provider (openai, mock) | No (default: openai) |
| `VLM_MODEL` | Model name (gpt-4o, gpt-4-vision-preview) | No (default: gpt-4o) |
| `VLM_API_KEY` | API key for VLM provider | Yes (for real VLM) |
| `VLM_BASE_URL` | Custom API base URL | No |
| `SUPABASE_URL` | Supabase project URL | No (for persistence) |
| `SUPABASE_ANON_KEY` | Supabase anonymous key | No (for persistence) |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase service role key | No (for persistence) |
| `SUPABASE_STORAGE_BUCKET` | Storage bucket name | No (default: satellite-images) |

## Usage

1. **Start the application:** `streamlit run app.py`
2. **Upload a satellite image** using the file uploader in the sidebar
3. **View metadata** in the expandable metadata panel (now includes spectral profile)
4. **Ask questions** in the chat interface:
   - "Describe this satellite image"
   - "Where does vegetation appear to be concentrated?"
   - "Are there any visible water bodies?"
   - "Which areas appear to be urban or built-up?"
   - "What type of land cover can you identify?"
   - "Calculate NDVI" (requires Red+NIR bands)
   - "Calculate NDWI" (requires Green+NIR bands)
   - "Calculate MNDWI" (requires Green+SWIR bands)
5. **Use view toggles** to switch between Original, Overlay, Mask Only, and Side-by-Side
6. **Adjust opacity** slider for overlay transparency
7. **Click "New Analysis"** to start fresh with a different image

### With Supabase Persistence Enabled:
- Sessions are automatically created and saved
- Images are uploaded to Supabase Storage
- Metadata is stored in Supabase Database
- Conversation history persists across page refreshes
- Previous sessions can be loaded from the sidebar
- **Analysis results are persisted with full provenance** (Phase 2)
- **Past analyses are displayed in the workspace** (Phase 2)

## Example Interactions

### Visual Questions (VLM-only)
```
User: "Describe this satellite image."
AI: "This image shows a mixed landscape with vegetated areas in the north, 
     urban development in the center, and what appears to be a water body 
     in the southeast. The resolution appears to be moderate..."

User: "Where is the vegetation concentrated?"
AI: "Based on the green coloration, vegetation is primarily concentrated 
     in the northern and western portions of the image. Note: True 
     vegetation analysis requires NIR bands for NDVI calculation."

User: "Is it dense vegetation?"
AI: "The vegetation in the northern region appears relatively dense based 
     on color saturation, but this is a visual estimate. Quantitative 
     density measurement would require multispectral data."
```

### Scientific Analysis (Deterministic Tools)
```
User: "Calculate NDVI"
System: [Determines NDVI analysis requested]
System: [Inspects spectral profile - checks for Red+NIR bands]
System: [Executes NDVI calculation on actual raster data]
System: [Persists result with statistics, band mapping, artifacts]
AI: "[NDVI Analysis Completed]
     **AI Explanation:** The NDVI analysis reveals...
     Mean NDVI: 0.42 (moderate vegetation)
     Vegetation (>0.3): 58.3%
     Water (<0): 4.1%
     Bare/Other: 37.6%
     Bands used: Red (Band 1), NIR (Band 4) [confidence: 0.9]"
```

```
User: "Calculate NDVI" (on RGB-only image)
System: [Checks spectral profile - NIR band missing]
AI: "[True NDVI requires Red and Near-Infrared (NIR) spectral bands. 
     The current image contains: Red (Band 1), Green (Band 2), Blue (Band 3). 
     Missing: nir. Cannot compute NDVI without appropriate multispectral data.]"
```

## Phase 2 Architectural Foundation

This section documents the Phase 2 architectural preparation. **No new analysis algorithms are implemented** beyond the existing NDVI/NDWI tools. The foundation enables safe, modular addition of future remote sensing tools.

### 1. VLM ↔ Scientific Computation Separation

**Problem**: In Phase 1, the VLM could hallucinate numerical results for scientific indices.

**Solution**: Strict separation of concerns:

```
User Question
    ↓
Intent Understanding (Orchestrator)
    ↓
Determine Required Analysis (Intent → Tool mapping)
    ↓
Check Dataset Capabilities (Spectral Profile)
    ↓
Scientific Analysis Tool (NDVITool, NDWITool)
    ↓
Actual Calculation (deterministic, on raster data)
    ↓
Structured Scientific Result (AnalysisResult)
    ↓
Persist Result (Database + Storage)
    ↓
VLM Explanation (consumes ONLY structured result)
    ↓
User Interface
```

**Key Principles**:
- VLM **never** generates scientific numerical results
- VLM **only** explains results that were actually computed
- If analysis tool cannot execute (missing bands), VLM is informed but **never invents values**
- Structured result includes: statistics, band mapping provenance, artifact references, processing status

### 2. Spectral Band Metadata Model

**Location**: `core/spectral_bands.py`

**Components**:

- **`SpectralRole` enum**: Standardized roles (RED, GREEN, BLUE, NIR, SWIR1, SWIR2, PANCHROMATIC, CIRRUS, COASTAL_AEROSOL, RED_EDGE1-3, WATER_VAPOR, THERMAL, UNKNOWN)
- **`SpectralBandInfo`**: Structured metadata per band
  - Index, name, dtype, description
  - Spectral properties: wavelength_min/max/center (nm), bandwidth (nm)
  - Role identification: spectral_role, confidence (0.0-1.0), source (metadata/config/inferred/user)
- **`DatasetSpectralProfile`**: Complete dataset profile
  - Band list with roles
  - Sensor/platform metadata
  - Capability queries: `can_compute_ndvi()`, `can_compute_ndwi()`, `has_role()`, `get_missing_roles()`
- **`build_spectral_profile_from_metadata()`**: Factory function from raw metadata
- **`create_analysis_band_mapping()`**: Validates analysis requirements against dataset
- **Sensor configs**: Known band layouts for Landsat 8/9, Sentinel-2, MODIS (used for inference when metadata incomplete)

**Design Decisions**:
- **No hard-coded band assumptions**: Band 4 is not always NIR. Roles determined from metadata descriptions, sensor config, or marked UNKNOWN.
- **Confidence tracking**: Each role assignment has confidence (0.0=unknown, 1.0=confirmed). Analysis tools can require minimum confidence.
- **Extensible**: New roles added to enum without breaking existing code.
- **Provenance**: Role source tracked (metadata_name, config, inferred, user) for auditability.

### 3. Scientific Analysis Result Architecture

**Location**: `core/analysis_result.py`, `services/analysis_service.py`, `services/session_service.py`

**Data Models**:

- **`AnalysisResult`**: Complete analysis record
  - Identity: id, session_id, image_id
  - Type: analysis_type (NDVI, NDWI, etc.), index_type (NDVI, MNDWI)
  - Status: PENDING → RUNNING → COMPLETED/FAILED/CANCELLED
  - Provenance: source_band_mapping (which bands used, with confidence), parameters
  - Results: statistics (mean, min, max, std, classifications), artifacts
  - Timing: created_at, started_at, completed_at, processing_time_ms
  - Tool info: tool_name, version
  - Error tracking: error_message, error_details (for FAILED status)
  - VLM linkage: vlm_explanation_id

- **`AnalysisStatistics`**: Structured statistics
  - Basic: min, max, mean, median, std, percentiles
  - Counts: valid/total/nodata pixels, coverage %
  - Classifications: vegetation%, water%, bare%, built_up%, snow_ice% (index-specific)
  - Custom classifications extensible

- **`BandMapping`**: Band usage provenance
  - Role → band_index, band_name, wavelength, confidence, source

- **`AnalysisArtifact`**: Storage references (not inline data)
  - storage_path, artifact_type (raster/visualization/mask/overlay/chart)
  - format (geotiff/png/jpg/npz), dimensions, CRS, transform
  - Large rasters stored in Supabase Storage, DB stores reference only

- **`AnalysisParameters`**: Reproducible parameters
  - Nodata handling, clipping, index-specific params (use_mndwi, soil_adjustment_factor)

**Persistence Flow** (`SessionService.execute_and_persist_analysis`):
1. Build spectral profile from metadata
2. Validate required bands available (with confidence threshold)
3. Create PENDING AnalysisResult
4. Mark RUNNING, execute tool
5. On success: compute statistics, upload raster/visualization to Storage
6. Mark COMPLETED with full provenance
7. On failure: mark FAILED with error details (never COMPLETED with error)

**Database Schema** (`analysis_results` table):
- UUID primary key, FK to sessions/images
- JSONB columns for: parameters, statistics, artifacts, band_mapping
- Indexes on session_id, image_id, analysis_type, created_at
- RLS enabled (service role bypasses for server operations)

**Storage Layout**:
```
satellite-images/
  {session_id}/
    {image_id}/
      original.tif
      analysis/
        ndvi/
          raster_abc123.tif          # Raw GeoTIFF output
          visualization_def456.png   # Colormap visualization
          mask_ghi789.png            # Binary/classification mask
        ndwi/
          ...
```

### 4. Analysis Tool Abstraction

**Location**: `tools/base_tool.py`, `tools/ndvi_tool.py`, `tools/ndwi_tool.py`

**Two Tool Hierarchies**:

1. **`BaseAnalysisTool`** (Phase 2 - new):
   - `compute(image_data, band_mapping, parameters)` → (result_array, AnalysisStatistics)
   - `get_output_raster_key()` / `get_visualization_key()` / `create_visualization()`
   - `validate_bands(spectral_profile, min_confidence)` → capability check
   - `execute()` orchestrates validation → compute → visualization → provenance
   - Returns: (result_dict, computed_band_mapping)

2. **`AnalysisTool`** (Legacy-compatible):
   - Wraps old interface (`execute(image_data, metadata, parameters) → dict`)
   - Maintains backward compatibility for existing code
   - NDVITool/NDWITool provide both implementations

**Adding New Tools**:
```python
class NewIndexTool(BaseAnalysisTool):
    def __init__(self):
        super().__init__("newindex", "newindex", [SpectralRole.RED, SpectralRole.SWIR1])
    
    def compute(self, image_data, band_mapping, parameters):
        # Deterministic calculation
        return result_array, AnalysisStatistics(...)
    
    def get_output_raster_key(self): return "newindex_data"
    def get_visualization_key(self): return "newindex_visualization"
    def create_visualization(self, arr): return rgb_array
```

No orchestrator/database/UI changes needed - auto-discovered via intent mapping.

### 5. Provenance Chain

Full traceability from question to explanation:

```
Analysis Session
  └─ Source Image (uploaded_images)
       └─ Spectral Profile (bands_metadata + inferred roles)
            └─ Scientific Analysis (analysis_results)
                 ├─ Parameters (AnalysisParameters)
                 ├─ Band Mapping (BandMapping[] with confidence/source)
                 ├─ Statistics (AnalysisStatistics)
                 ├─ Artifacts (AnalysisArtifact[] → Storage paths)
                 └─ Status (COMPLETED/FAILED with error details)
                      └─ VLM Explanation (conversation_messages with tool_message)
```

**Guarantees**:
- Failed analysis → FAILED status, error recorded, no VLM explanation of fake results
- Successful analysis → COMPLETED, artifacts in Storage, statistics in DB
- Band mapping shows exactly which bands used, with confidence and source
- Processing time recorded
- Tool version tracked for reproducibility

## Scientific Integrity

RemoteSense AI maintains scientific honesty by:

- **Never inventing spectral data** - Clearly states when bands are missing
- **Distinguishing interpretation from measurement** - Uses "appears to be", "likely", "visual interpretation"
- **Flagging approximations** - VARI labeled as "RGB visual proxy estimate, not true NDVI"
- **Acknowledging scale limitations** - Area calculations noted as pixel percentages without GSD
- **VLM never computes** - Only explains actual computed results
- **Failed analyses visible** - FAILED status with error, never presented as success

## Phase 3: Graph Memory & MCP Integration (Complete)

Phase 3 implements the Graph Memory system and Model Context Protocol (MCP) server for secure, authorized tool access.

### 1. Graph Memory Architecture

**Location**: `core/graph_memory.py`, `services/graph_memory_service.py`

**Purpose**: Maintains an analytical knowledge graph for each session, enabling:
- Historical context retrieval across conversations
- Relationship tracking between sessions, images, analyses, results, artifacts
- Structured querying for VLM context enrichment

**Graph Model**:
- **Nodes** (`GraphNode`): Session, Image, Analysis, Result, Artifact, Observation, Geographic Reference, Band, Sensor, Conversation Message
- **Edges** (`GraphEdge`): CONTAINS, HAS, GENERATED, PROCESSED_BY, GENERATED_BY, EXPLAINED_BY, REFERENCES, BELONGS_TO
- **Session Isolation**: All nodes/edges tagged with `session_id`; cross-session access blocked at service level

**Core Operations**:
```python
# Query operations (read-only)
query_graph_memory(session_id, user_id, query_type, ...)
# query_types: get_session_graph, find_analyses_for_image, get_analysis_history,
#              get_result_for_analysis, get_artifacts_for_result,
#              find_analyses_by_type, get_session_stats

# Write operations (orchestrator/system use only)
create_node(session_id, node_type, entity_id, entity_type, properties)
create_edge(source_node_id, target_node_id, edge_type, properties, session_id)

# High-level graph building
build_graph_from_session(session_id)  # Rebuilds full graph from DB
```

**Database Schema** (`graph_nodes`, `graph_edges` tables):
- UUID primary keys
- Foreign key relationships to primary tables via `entity_id` + `entity_type`
- Session isolation via `session_id` column + RLS policies
- JSONB properties for extensible metadata

### 2. MCP Tool Registry

**Location**: `services/mcp_server.py`, `services/mcp_tools.py`

**Purpose**: Exposes authorized tools to the VLM via Model Context Protocol with strict input validation and authorization.

**Registered Tools**:

| Tool | Category | Auth | Session | Purpose |
|------|----------|------|---------|---------|
| `memory_query` | graph_memory | ✅ | ✅ | Query Graph Memory for historical context |
| `memory_write` | graph_memory | ✅ | ✅ | Create/update nodes/edges (system/orchestrator use) |
| `analysis_retrieve` | analysis_retrieval | ✅ | ✅ | Retrieve persisted scientific analysis results |
| `session_management` | session_management | ✅ | ❌ | Create/list/get/reset/delete sessions |
| `image_inspection` | image_inspection | ✅ | ✅ | Inspect image metadata, spectral capabilities |

**MCP Server Features**:
- **Input Validation**: JSON Schema validation on all tool inputs
- **Authorization**: `requires_auth` + `requires_session` flags enforced per tool
- **Context**: Execution context includes `session_id`, `user_id` for authorization
- **Error Handling**: Structured `MCPToolResult` with success/error/data/metadata

**Tool Details**:

1. **`memory_query`** - Safe Graph Memory retrieval
   ```json
   {
     "query_type": "get_session_graph | find_analyses_for_image | get_analysis_history | 
                    get_result_for_analysis | get_artifacts_for_result | 
                    find_analyses_by_type | get_session_stats",
     "session_id": "optional (from context)",
     "image_id": "optional",
     "analysis_id": "optional",
     "result_id": "optional",
     "analysis_type": "optional (ndvi, ndwi, mndwi, evi, savi, vari, ndbi, ndsi, land_cover, water_detection)"
   }
   ```

2. **`memory_write`** - Graph construction (orchestrator use)
   ```json
   {
     "operation": "create_node | create_edge | update_node | delete_node | delete_edge",
     "session_id": "optional",
     "node_type": "session | image | analysis | result | artifact | observation | ...",
     "entity_id": "primary table ID",
     "entity_type": "analysis_sessions | uploaded_images | analysis_results | ...",
     "source_node_id": "for edges",
     "target_node_id": "for edges",
     "edge_type": "contains | has | generated | processed_by | generated_by | explained_by | references | belongs_to"
   }
   ```

3. **`analysis_retrieve`** - Persisted scientific results
   ```json
   {
     "query_type": "get_latest_analysis | get_analysis_by_id | get_analyses_for_session | 
                    get_analyses_for_image | get_analyses_by_type | get_failed_analyses",
     "session_id": "optional",
     "image_id": "optional",
     "analysis_id": "optional",
     "analysis_type": "optional",
     "status": "optional (pending, running, completed, failed, cancelled)"
   }
   ```

4. **`session_management`** - Session lifecycle
   ```json
   {
     "operation": "create_session | list_sessions | get_session | reset_session | delete_session",
     "session_id": "for operations on specific session",
     "session_name": "optional (for create)"
   }
   ```

5. **`image_inspection`** - Image metadata and capabilities
   ```json
   {
     "query_type": "get_metadata | get_spectral_profile | check_ndvi_capability | 
                    check_ndwi_capability | list_available_analyses",
     "session_id": "optional",
     "image_id": "optional (defaults to session's current image)"
   }
   ```

### 3. Orchestrator MCP Integration

**Location**: `core/orchestrator.py`

**New Methods**:
- `query_graph_memory()` - Queries historical context
- `retrieve_analysis()` - Retrieves persisted scientific results
- `inspect_image()` - Inspects current image capabilities
- `manage_session()` - Session operations
- `should_query_memory()` - Determines if historical retrieval needed
- `route_request()` - Main entry point routing to analysis/memory/VLM

**Routing Logic**:
```python
routing = orchestrator.route_request(
    query="What was the NDVI from my previous analysis?",
    metadata=current_metadata,
    session_id=session_id,
    user_id=user_id
)
# Returns: {intent, needs_analysis, needs_memory, memory_data, analysis_result, tool_message}
```

**Decision Flow**:
1. **Historical Query** → `needs_memory=True` → Query Graph Memory → Include in VLM context
2. **Scientific Analysis** → `needs_analysis=True` → Check existing results → Execute tool if needed
3. **General Question** → `needs_analysis=False, needs_memory=False` → Direct VLM

**Scientific Grounding**:
- VLM **never** computes scientific values
- VLM **only** explains structured `AnalysisResult` objects
- Historical queries return actual persisted data, not VLM reconstruction
- Failed analyses remain retrievable with error details

### 4. Security Boundaries

**Authorization Model**:
- All MCP tools require `user_id` (via `requires_auth`)
- Session-scoped tools require matching `session_id`
- Cross-session access blocked at service level
- Cross-user access blocked by RLS + context validation

**Input Validation**:
- JSON Schema validation on all tool inputs
- Required field checking
- Type validation (string, integer, enum)
- Enum value validation

**Prohibited Operations**:
- ❌ Arbitrary SQL execution
- ❌ Arbitrary filesystem/Storage path access
- ❌ Shell command execution
- ❌ Supabase service-role operations
- ❌ Another user's data access
- ❌ Credential exposure to VLM

**Data Flow**:
```
User Question
    ↓
Orchestrator.route_request() (classifies intent)
    ↓
If needs_memory: MCP memory_query (session-scoped, authorized)
If needs_analysis: SessionService.execute_and_persist_analysis() (deterministic tool)
If VLM: Direct VLM call with structured context
    ↓
VLM receives ONLY verified structured data
    ↓
Response persisted to conversation_messages
```

### 5. Session Isolation

- Each session has isolated Graph Memory (`session_id` on all nodes/edges)
- MCP tools validate session ownership before operations
- `session_management` tool allows listing/creating sessions but not cross-session data access
- New session = fresh context (Graph Memory, conversation history, image)

**Verification Tests**:
- Cross-session Graph Memory access blocked
- Cross-user data access blocked
- Invalid session ID handled gracefully
- SQL injection attempts in session_id handled

### 6. Graph Memory UI Integration

**Minimal UI Changes** (`app.py`):
- Session selector in sidebar for switching sessions
- Past analyses panel shows historical results with statistics/band mapping
- Chat history loads from database on session load
- No raw MCP protocol exposed to user
- States shown: "Retrieving previous context", "Running analysis", "Retrieving stored result", "Error"

## Development Phases

- **Phase 1** (Complete): Conversational VLM foundation with metadata extraction
- **Phase 1A** (Complete): Supabase persistence, session management, storage
- **Phase 2 Foundation** (Complete): Architectural preparation for deterministic tools
  - Spectral band metadata model
  - Analysis result persistence with provenance
  - VLM/computation separation
  - Tool abstraction
  - Existing NDVI/NDWI tools refactored to new architecture
- **Phase 3** (Complete): Graph Memory & MCP Integration
  - Analytical knowledge graph with session isolation
  - MCP server with 5 authorized tools
  - Orchestrator routing (memory/analysis/VLM)
  - Security authorization and input validation
  - Session isolation and historical context retrieval
- **Phase 4** (Planned): Temporal analysis & change detection
- **Phase 5** (Planned): Production polish & agent refinement

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test modules
pytest tests/test_core.py -v
pytest tests/test_integration.py -v
pytest tests/test_services.py -v
pytest tests/test_phase2_foundation.py -v
```

**Test Coverage**:
- Phase 1/1A: Metadata parsing, intent classification, VLM engine, session persistence
- Phase 2 Foundation: Spectral band models, analysis result models, band mapping, capability checking, sensor config inference

## License

MIT License - See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest tests/`
5. Submit a pull request