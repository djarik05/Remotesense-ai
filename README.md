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

## Development Phases

- **Phase 1** (Complete): Conversational VLM foundation with metadata extraction
- **Phase 1A** (Complete): Supabase persistence, session management, storage
- **Phase 2 Foundation** (Complete): Architectural preparation for deterministic tools
  - Spectral band metadata model
  - Analysis result persistence with provenance
  - VLM/computation separation
  - Tool abstraction
  - Existing NDVI/NDWI tools refactored to new architecture
- **Phase 2A** (Planned): Additional tools (EVI, SAVI, NDBI, Land Cover, Water Detection)
- **Phase 3** (Planned): Visual overlay & dynamic render system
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