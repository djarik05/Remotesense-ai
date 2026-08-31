import streamlit as st
import numpy as np
from PIL import Image
import os
import tempfile
from pathlib import Path
import uuid
import cv2
import json

from core import MetadataParser, Orchestrator, create_vlm_engine, DatasetSpectralProfile
from core.nl_intent import AnalysisCapability, RequestType, AnalysisPlanner
from config import config
from services import get_session_service, is_supabase_configured, is_supabase_admin_configured
from visualization import (
    apply_colormap, normalize_for_display, blend_images, create_side_by_side,
    create_geospatial_overlay, create_comparison_visualization
)
from tools import NDVITool, NDWITool, get_tool_registry
from core.analysis_result import AnalysisType, AnalysisParameters, AnalysisStatus
from core.spectral_bands import SpectralRole
from core.workflow_executor import WorkflowExecutor, StepExecutionContext


st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def init_session_state():
    """Initialize session state variables."""
    if "parser" not in st.session_state:
        st.session_state.parser = MetadataParser(
            max_raster_size_mb=config.MAX_IMAGE_SIZE_MB,
            max_dimension=config.MAX_IMAGE_DIMENSION
        )
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = Orchestrator()
    if "vlm_engine" not in st.session_state:
        st.session_state.vlm_engine = create_vlm_engine(
            provider=config.VLM_PROVIDER,
            api_key=config.VLM_API_KEY,
            model=config.VLM_MODEL,
            base_url=config.VLM_BASE_URL
        )
    if "session_service" not in st.session_state:
        st.session_state.session_service = get_session_service()
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
    if "current_image" not in st.session_state:
        st.session_state.current_image = None
    if "current_metadata" not in st.session_state:
        st.session_state.current_metadata = None
    if "current_image_record" not in st.session_state:
        st.session_state.current_image_record = None
    if "image_preview" not in st.session_state:
        st.session_state.image_preview = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "processing" not in st.session_state:
        st.session_state.processing = False
    if "view_mode" not in st.session_state:
        st.session_state.view_mode = "original"
    if "opacity" not in st.session_state:
        st.session_state.opacity = 0.5
    if "analysis_layer" not in st.session_state:
        st.session_state.analysis_layer = None
    if "persistence_available" not in st.session_state:
        st.session_state.persistence_available = (
            is_supabase_configured() and is_supabase_admin_configured()
        )


def reset_analysis():
    """Reset the analysis state for a new image (creates new session if persistence available)."""
    old_session_id = st.session_state.session_id
    persistence_was_available = st.session_state.persistence_available
    
    # If persistence is available, reset the old session
    if persistence_was_available and old_session_id:
        try:
            st.session_state.session_service.reset_session(old_session_id)
        except Exception as e:
            st.warning(f"Could not reset previous session: {e}")
    
    # Create new session if persistence is available
    new_session_id = None
    if persistence_was_available:
        try:
            session = st.session_state.session_service.create_session()
            new_session_id = session["id"]
        except Exception as e:
            st.error(f"Failed to create new session: {e}")
            st.session_state.persistence_available = False
    
    # Update session_id (None if persistence failed or not available)
    st.session_state.session_id = new_session_id
    
    # Reset local state
    st.session_state.orchestrator.reset_context()
    st.session_state.current_image = None
    st.session_state.current_metadata = None
    st.session_state.current_image_record = None
    st.session_state.image_preview = None
    st.session_state.chat_history = []
    st.session_state.analysis_layer = None
    st.session_state.view_mode = "original"


def handle_image_upload(uploaded_file):
    """Process uploaded image file and persist to Supabase."""
    if uploaded_file is None:
        return
    
    # Ensure we have a session
    if st.session_state.persistence_available and not st.session_state.session_id:
        try:
            session = st.session_state.session_service.create_session()
            st.session_state.session_id = session["id"]
        except Exception as e:
            st.error(f"Failed to create session: {e}")
            st.session_state.persistence_available = False
    
    file_data = uploaded_file.getvalue()
    filename = uploaded_file.name
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as tmp:
        tmp.write(file_data)
        tmp_path = tmp.name
    
    try:
        if st.session_state.persistence_available and st.session_state.session_id:
            # Use persistent storage
            image_record, image_data, preview = st.session_state.session_service.upload_and_store_image(
                session_id=st.session_state.session_id,
                file_data=file_data,
                filename=filename,
                temp_path=tmp_path
            )
            
            st.session_state.current_image_record = image_record
            st.session_state.current_metadata = build_metadata_from_record(image_record)
            
            # Add to orchestrator's session images
            st.session_state.orchestrator.add_session_image(
                image_id=image_record["id"],
                metadata=st.session_state.current_metadata,
                image_data=image_data
            )
            
            # Set as active image
            st.session_state.orchestrator.set_active_image(
                image_id=image_record["id"],
                metadata=st.session_state.current_metadata,
                image_data=image_data
            )
            
            # Load chat history from database
            db_messages = st.session_state.session_service.get_conversation_history(st.session_state.session_id)
            st.session_state.chat_history = [
                {"role": msg["role"], "content": msg["content"]} 
                for msg in db_messages
            ]
            
            st.success(f"Loaded: {image_record['original_filename']} ({image_record['width']}x{image_record['height']}, {image_record['band_count']} bands) ✓ Saved to database")
        else:
            # Fallback to in-memory only (Phase 1 behavior)
            metadata = st.session_state.parser.parse(tmp_path)
            image_data, _ = st.session_state.parser.read_image_data(tmp_path)
            preview = st.session_state.parser.get_rgb_preview(tmp_path)
            
            st.session_state.current_metadata = metadata
            st.session_state.chat_history = []
            
            # Add to orchestrator
            st.session_state.orchestrator.add_session_image(
                image_id="memory_" + str(uuid.uuid4())[:8],
                metadata=metadata,
                image_data=image_data
            )
            st.session_state.orchestrator.set_active_image(
                image_id="memory_" + str(uuid.uuid4())[:8],
                metadata=metadata,
                image_data=image_data
            )
            
            st.success(f"Loaded: {metadata['file_name']} ({metadata['width']}x{metadata['height']}, {metadata['band_count']} bands) (In-memory only)")
        
        # Common state updates
        st.session_state.current_image = image_data
        st.session_state.image_preview = preview
        
        # For GeoTIFF, also load all bands for scientific analysis
        if st.session_state.current_metadata.get("format") == "GeoTIFF":
            try:
                full_band_data, _ = st.session_state.parser.read_all_bands(tmp_path)
                st.session_state.current_image_full = full_band_data
            except Exception:
                st.session_state.current_image_full = image_data
        else:
            st.session_state.current_image_full = image_data
        st.session_state.analysis_layer = None
        st.session_state.view_mode = "original"
        
    except Exception as e:
        st.error(f"Error loading image: {str(e)}")
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass


def format_metadata_value(value: Any, default: str = "Not available") -> str:
    """Format a metadata value for display, handling None values."""
    if value is None:
        return default
    return str(value)


def build_metadata_from_record(image_record: dict) -> dict:
    """Build metadata dict from database image record."""
    res_x = image_record.get("resolution_x")
    res_y = image_record.get("resolution_y")
    res_unit = image_record.get("resolution_unit")
    
    if res_x is not None and res_y is not None:
        resolution = {"x": res_x, "y": res_y, "unit": res_unit or ""}
    else:
        resolution = None
    
    return {
        "file_name": image_record["original_filename"],
        "format": image_record["file_type"],
        "width": image_record["width"],
        "height": image_record["height"],
        "band_count": image_record["band_count"],
        "crs": image_record.get("crs"),
        "bounds": image_record.get("bounds"),
        "resolution": resolution,
        "dtype": image_record.get("dtype"),
        "nodata": image_record.get("nodata_value"),
        "acquisition_date": image_record.get("acquisition_date"),
        "driver": image_record.get("driver"),
        "is_georeferenced": image_record.get("is_georeferenced", False),
        "bands": image_record.get("bands_metadata", []),
    }


def format_resolution(res: Any) -> str:
    """Format resolution for display."""
    if isinstance(res, dict) and res.get("x") is not None and res.get("y") is not None:
        return f"{res['x']:.4f} × {res['y']:.4f} {res.get('unit', '')}"
    return "Not available"


def render_metadata_panel(metadata: dict):
    """Render metadata expander."""
    with st.expander("📋 Image Metadata", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Basic Information**")
            st.write(f"**File:** {format_metadata_value(metadata.get('file_name'))}")
            st.write(f"**Format:** {format_metadata_value(metadata.get('format'))}")
            st.write(f"**Dimensions:** {format_metadata_value(metadata.get('width'))} × {format_metadata_value(metadata.get('height'))}")
            st.write(f"**Bands:** {format_metadata_value(metadata.get('band_count'))}")
            st.write(f"**Data Type:** {format_metadata_value(metadata.get('dtype'))}")
            st.write(f"**Mode:** {format_metadata_value(metadata.get('mode'))}")
        
        with col2:
            st.write("**Geospatial Information**")
            st.write(f"**CRS:** {format_metadata_value(metadata.get('crs'))}")
            st.write(f"**Bounds:** {format_metadata_value(metadata.get('bounds'))}")
            st.write(f"**Resolution:** {format_resolution(metadata.get('resolution'))}")
            st.write(f"**Acquisition Date:** {format_metadata_value(metadata.get('acquisition_date'))}")
            st.write(f"**Georeferenced:** {'Yes' if metadata.get('is_georeferenced') else 'No'}")
        
        bands = metadata.get('bands', [])
        if bands:
            st.write("**Band Information**")
            for band in bands:
                if isinstance(band, dict):
                    role_info = ""
                    if "spectral_role" in band:
                        role_info = f" → {band['spectral_role']}"
                    st.write(f"  • Band {band.get('index', '?')}: {band.get('name', 'Unknown')} ({band.get('dtype', 'Unknown')}){role_info}")
                else:
                    st.write(f"  • {band}")
        
        # Show spectral profile if available
        if "spectral_profile" in st.session_state and st.session_state.spectral_profile:
            profile = st.session_state.spectral_profile
            st.write("**Spectral Profile**")
            for band in profile.bands:
                if band.spectral_role != SpectralRole.UNKNOWN:
                    conf = f" (conf: {band.role_confidence:.1f}, src: {band.role_source})"
                    wl = f" λ={band.wavelength_center_nm:.0f}nm" if band.wavelength_center_nm else ""
                    st.write(f"  • Band {band.index}: {band.name} → **{band.spectral_role.value}**{wl}{conf}")


def render_image_viewer():
    """Render the interactive image viewer."""
    if st.session_state.image_preview is None:
        st.info("👆 Upload a satellite image to begin analysis")
        return
    
    # Show image selector if multiple images in session
    session_images = st.session_state.orchestrator.get_session_image_ids()
    if len(session_images) > 1:
        st.markdown("**📂 Session Images:**")
        img_cols = st.columns(min(len(session_images), 4))
        for i, img_id in enumerate(session_images):
            with img_cols[i % 4]:
                meta = st.session_state.orchestrator.get_session_image_metadata(img_id)
                active = img_id == st.session_state.orchestrator.context.current_image_id
                label = f"{'🟢 ' if active else ''}{meta.get('file_name', img_id[:8])}"
                if st.button(label, key=f"select_img_{img_id}", use_container_width=True):
                    # Switch active image
                    img_meta = st.session_state.orchestrator.get_session_image_metadata(img_id)
                    img_data = None
                    if st.session_state.persistence_available and st.session_state.session_id:
                        # Load from storage
                        img_record = st.session_state.session_service.get_image(img_id)
                        if img_record:
                            img_data, preview = st.session_state.session_service.load_image_from_storage(img_record["storage_path"])
                    if img_data is not None:
                        st.session_state.orchestrator.set_active_image(img_id, img_meta, img_data)
                        st.session_state.current_metadata = img_meta
                        st.session_state.current_image = img_data
                        st.session_state.image_preview = preview
                        st.session_state.current_image_record = img_record if st.session_state.persistence_available else None
                        st.session_state.analysis_layer = None
                        st.rerun()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("📷 Original", use_container_width=True, type="primary" if st.session_state.view_mode == "original" else "secondary"):
            st.session_state.view_mode = "original"
            st.rerun()
    with col2:
        if st.button("🎨 Overlay", use_container_width=True, type="primary" if st.session_state.view_mode == "overlay" else "secondary"):
            st.session_state.view_mode = "overlay"
            st.rerun()
    with col3:
        if st.button("🎭 Mask Only", use_container_width=True, type="primary" if st.session_state.view_mode == "mask" else "secondary"):
            st.session_state.view_mode = "mask"
            st.rerun()
    with col4:
        if st.button("↔️ Side-by-Side", use_container_width=True, type="primary" if st.session_state.view_mode == "sidebyside" else "secondary"):
            st.session_state.view_mode = "sidebyside"
            st.rerun()
    
    # Show comparison view if we have comparison data
    if st.session_state.view_mode == "comparison" and st.session_state.get("comparison_visualization"):
        st.image(st.session_state.comparison_visualization, use_container_width=True, caption="Comparison Visualization")
        return
    
    if st.session_state.view_mode == "overlay" and st.session_state.analysis_layer is not None:
        st.session_state.opacity = st.slider(
            "Overlay Opacity", 0.0, 1.0, st.session_state.opacity, 0.05,
            help="Adjust transparency of analysis overlay"
        )
    
    if st.session_state.view_mode == "original":
        st.image(st.session_state.image_preview, use_container_width=True, caption="Original Image")
    
    elif st.session_state.view_mode == "overlay" and st.session_state.analysis_layer is not None:
        blended = blend_images(st.session_state.image_preview, st.session_state.analysis_layer, st.session_state.opacity)
        st.image(blended, use_container_width=True, caption=f"Analysis Overlay (α={st.session_state.opacity:.2f})")
    
    elif st.session_state.view_mode == "mask" and st.session_state.analysis_layer is not None:
        st.image(st.session_state.analysis_layer, use_container_width=True, caption="Analysis Mask")
    
    elif st.session_state.view_mode == "sidebyside" and st.session_state.analysis_layer is not None:
        sidebyside = create_side_by_side(st.session_state.image_preview, st.session_state.analysis_layer)
        st.image(sidebyside, use_container_width=True, caption="Side-by-Side Comparison")
    
    elif st.session_state.view_mode == "geospatial" and st.session_state.analysis_layer is not None:
        # Geospatial overlay with coordinate info
        metadata = st.session_state.current_metadata
        bounds = metadata.get("bounds")
        crs = metadata.get("crs")
        if bounds:
            # Parse bounds string
            try:
                bounds_str = bounds.strip("[]")
                bounds_vals = [float(x.strip()) for x in bounds_str.split(",")]
                if len(bounds_vals) == 4:
                    geo_overlay = create_geospatial_overlay(
                        st.session_state.image_preview,
                        st.session_state.analysis_layer,
                        metadata,
                        bounds=tuple(bounds_vals),
                        crs=crs
                    )
                    st.image(geo_overlay, use_container_width=True, caption="Geospatial Overlay")
                else:
                    st.image(st.session_state.analysis_layer, use_container_width=True, caption="Analysis (bounds format unrecognized)")
            except Exception:
                st.image(st.session_state.analysis_layer, use_container_width=True, caption="Analysis (geospatial info unavailable)")
        else:
            st.image(st.session_state.analysis_layer, use_container_width=True, caption="Analysis (no geospatial bounds)")
    
    elif st.session_state.analysis_layer is None and st.session_state.view_mode != "original":
        st.info("Run an analysis first to generate visualization layer")


def render_chat_interface():
    """Render the chat interface."""
    st.markdown("### 💬 AI Assistant")
    
    vlm_engine = st.session_state.vlm_engine
    is_mock = type(vlm_engine).__name__ == "MockEngine"
    
    if is_mock:
        st.info("ℹ️ Running in demo mode (Mock VLM). Set a valid VLM_API_KEY in .env for real AI analysis.")
    elif not vlm_engine.is_available():
        st.warning("⚠️ VLM not configured. Set VLM_API_KEY in .env file.")
    
    # Show persistence status
    if st.session_state.persistence_available:
        st.caption("💾 Persistence: Connected")
    else:
        st.caption("⚠️ Persistence: Not configured (in-memory only)")
    
    if st.session_state.current_image is None:
        st.info("📤 Upload an image to start chatting with the AI assistant")
        return
    
    chat_container = st.container()
    
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    
    if prompt := st.chat_input("Ask about the satellite image...", disabled=st.session_state.processing):
        # Add user message to local state
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.session_state.orchestrator.update_context(user_message=prompt)
        
        # Persist user message to database
        if st.session_state.persistence_available and st.session_state.session_id:
            try:
                image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                intent = st.session_state.orchestrator.classify_intent(prompt, st.session_state.current_metadata)
                st.session_state.session_service.add_user_message(
                    session_id=st.session_state.session_id,
                    content=prompt,
                    image_id=image_id,
                    intent_type=intent.type.value
                )
            except Exception as e:
                st.warning(f"Could not save message: {e}")
        
        st.session_state.processing = True
        st.rerun()
    
    # Process chat if needed (this runs on rerun after user sends message)
    if st.session_state.processing:
        process_chat_response()


def format_workflow_response(request, workflow_result):
    """Format a workflow execution result into a user-friendly response."""
    if not workflow_result.success:
        return f"❌ Analysis workflow failed: {workflow_result.error}"
    
    scientific_results = workflow_result.scientific_results
    if not scientific_results:
        return "✅ Workflow completed but no scientific results produced."
    
    # Use the last scientific result as primary
    result = scientific_results[-1]
    capability = result.get("capability", "analysis")
    stats = result.get("statistics", {})
    comparison = workflow_result.final_result.get("comparison")
    
    response = f"## {capability.upper()} Analysis Completed\n\n"
    
    if stats:
        response += "**Statistics:**\n"
        if stats.get("mean") is not None:
            response += f"• Mean: {stats['mean']:.4f}\n"
        if stats.get("min") is not None and stats.get("max") is not None:
            response += f"• Range: {stats['min']:.4f} – {stats['max']:.4f}\n"
        if stats.get("std") is not None:
            response += f"• Std Dev: {stats['std']:.4f}\n"
        if stats.get("valid_pixel_count") is not None:
            response += f"• Valid Pixels: {stats['valid_pixel_count']:,} / {stats.get('total_pixels', 0):,}\n"
        
        # Classification breakdown
        if stats.get("vegetation_percentage") is not None:
            response += f"• Vegetation: {stats['vegetation_percentage']:.1f}%\n"
        if stats.get("water_percentage") is not None:
            response += f"• Water: {stats['water_percentage']:.1f}%\n"
        if stats.get("bare_percentage") is not None:
            response += f"• Bare/Other: {stats['bare_percentage']:.1f}%\n"
    
    # Add comparison details if available
    if comparison:
        response += "\n**Comparison Results:**\n"
        stats_comp = comparison.get("statistics_comparison", {})
        for key, vals in stats_comp.items():
            if vals.get("difference") is not None:
                diff = vals["difference"]
                pct = vals.get("percent_change")
                response += f"• {key}: Δ={diff:+.4f}"
                if pct is not None:
                    response += f" ({pct:+.1f}%)"
                response += "\n"
        
        # Compatibility warnings
        compat = comparison.get("compatibility", {})
        if compat.get("warnings"):
            response += "\n⚠️ **Compatibility Warnings:**\n"
            for w in compat["warnings"]:
                response += f"• {w}\n"
        if compat.get("issues"):
            response += "\n❌ **Compatibility Issues:**\n"
            for i in compat["issues"]:
                response += f"• {i}\n"
    
    response += "\n[VERIFIED SCIENTIFIC RESULT] This result was computed from actual raster data."
    
    return response


def generate_vlm_explanation_for_workflow(structured_request, workflow_result, user_question):
    """Generate VLM explanation for workflow results using grounded scientific context."""
    try:
        vlm_engine = st.session_state.vlm_engine
        if not vlm_engine or not vlm_engine.is_available():
            return None
        
        # Build structured context from verified scientific results
        scientific_results = workflow_result.scientific_results
        if not scientific_results:
            return None
        
        # Use the last scientific result as primary
        result = scientific_results[-1]
        capability = result.get("capability", "analysis")
        
        # Build context summary
        context_summary = st.session_state.orchestrator.get_context_summary()
        
        # Add scientific result details
        stats = result.get("statistics", {})
        result_summary = f"=== {capability.upper()} Analysis Result ===\n"
        if stats:
            result_summary += f"Mean: {stats.get('mean', 'N/A'):.4f}\n" if stats.get('mean') is not None else ""
            result_summary += f"Range: {stats.get('min', 'N/A'):.4f} – {stats.get('max', 'N/A'):.4f}\n" if stats.get('min') is not None and stats.get('max') is not None else ""
            result_summary += f"Std Dev: {stats.get('std', 'N/A'):.4f}\n" if stats.get('std') is not None else ""
            result_summary += f"Valid Pixels: {stats.get('valid_pixel_count', 0):,} / {stats.get('total_pixels', 0):,}\n"
            if stats.get('vegetation_percentage') is not None:
                result_summary += f"Vegetation: {stats['vegetation_percentage']:.1f}%\n"
            if stats.get('water_percentage') is not None:
                result_summary += f"Water: {stats['water_percentage']:.1f}%\n"
            if stats.get('bare_percentage') is not None:
                result_summary += f"Bare/Other: {stats['bare_percentage']:.1f}%\n"
        
        # Add comparison details if available
        comparison = workflow_result.final_result.get("comparison")
        if comparison:
            result_summary += "\nComparison Results:\n"
            stats_comp = comparison.get("statistics_comparison", {})
            for key, vals in stats_comp.items():
                if vals.get("difference") is not None:
                    diff = vals["difference"]
                    pct = vals.get("percent_change")
                    result_summary += f"• {key}: Δ={diff:+.4f}"
                    if pct is not None:
                        result_summary += f" ({pct:+.1f}%)"
                    result_summary += "\n"
        
        result_summary += "\n[VERIFIED SCIENTIFIC RESULT] This result was computed from actual raster data."
        
        # Prepare enhanced prompt for VLM
        enhanced_prompt = (
            f"{context_summary}\n\n"
            f"User Question: {user_question}\n\n"
            f"Verified Scientific Analysis Result:\n{result_summary}\n\n"
            f"Please explain this {capability} analysis result to the user. "
            f"Reference the actual computed statistics and their scientific meaning. "
            f"Do not fabricate values - only reference what is provided in the analysis result. "
            f"Include relevant scientific context and limitations."
        )
        
        # Get VLM explanation
        explanation = vlm_engine.analyze(
            st.session_state.current_image,
            enhanced_prompt,
            st.session_state.chat_history[:-1]
        )
        
        return explanation
    except Exception as e:
        # Log error but don't fail the response
        import logging
        logging.getLogger(__name__).error(f"VLM explanation generation failed: {e}")
        return None


def process_chat_response():
    """Process the assistant response to the latest user message."""
    with st.chat_message("assistant"):
        with st.spinner("🛰️ Analyzing satellite imagery..."):
            try:
                user_question = st.session_state.chat_history[-1]["content"]
                
                # ==================== Phase 6: Analysis Planner Integration ====================
                # Try to parse as structured analytical request
                structured_request = None
                workflow_result = None
                
                if st.session_state.current_metadata:
                    structured_request = st.session_state.orchestrator.parse_analytical_request(
                        query=user_question,
                        session_id=st.session_state.session_id,
                        user_id=st.session_state.session_id
                    )
                    
                    # If we have a structured request that requires workflow execution
                    if (structured_request.request_type in (RequestType.SCIENTIFIC_ANALYSIS, 
                                                            RequestType.IMAGE_COMPARISON,
                                                            RequestType.HISTORICAL_RETRIEVAL,
                                                            RequestType.VISUALIZATION_REQUEST,
                                                            RequestType.REPORT_GENERATION) and
                        structured_request.confidence > 0.5):
                        
                        # Create workflow from request
                        workflow = st.session_state.orchestrator.create_workflow_from_request(structured_request)
                        
                        # Get graph memory service if available
                        graph_memory_service = None
                        if st.session_state.persistence_available:
                            try:
                                from services import get_graph_memory_service
                                graph_memory_service = get_graph_memory_service()
                            except Exception:
                                pass
                        
                        # Prepare execution context with graph memory service
                        exec_context = StepExecutionContext(
                            workflow=workflow,
                            step=None,  # Will be set per step
                            orchestrator=st.session_state.orchestrator,
                            session_id=st.session_state.session_id or "",
                            user_id=st.session_state.session_id or "",
                            session_service=st.session_state.session_service,
                            graph_memory_service=graph_memory_service,
                            tool_registry=get_tool_registry(),
                            current_image_data=st.session_state.get("current_image_full", st.session_state.current_image),
                            current_metadata=st.session_state.current_metadata,
                            current_image_id=st.session_state.current_image_record["id"] if st.session_state.current_image_record else "",
                            session_images=st.session_state.orchestrator.session_images
                        )
                        
                        # Execute workflow
                        executor = WorkflowExecutor(st.session_state.orchestrator)
                        workflow_result = executor.execute_workflow(workflow, exec_context)
                        
                        # If workflow succeeded, format response with VLM explanation
                        if workflow_result.success and workflow_result.final_result:
                            response = format_workflow_response(structured_request, workflow_result)
                            
                            # Generate VLM explanation for the verified scientific results
                            if workflow_result.scientific_results:
                                vlm_explanation = generate_vlm_explanation_for_workflow(
                                    structured_request, workflow_result, user_question
                                )
                                if vlm_explanation:
                                    response += f"\n\n**AI Explanation:**\n{vlm_explanation}"
                            
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                            st.session_state.orchestrator.update_context(assistant_response=response)
                            st.session_state.processing = False
                            st.rerun()
                            return
                
                # ==================== Fallback to existing routing ====================
                # Use the new MCP-integrated routing
                routing = st.session_state.orchestrator.route_request(
                    query=user_question,
                    metadata=st.session_state.current_metadata,
                    session_id=st.session_state.session_id,
                    user_id=st.session_state.session_id  # Using session_id as user_id for now
                )
                
                intent = routing["intent"]
                needs_analysis = routing["needs_analysis"]
                needs_memory = routing["needs_memory"]
                needs_comparison = routing.get("needs_comparison", False)
                needs_image_management = routing.get("needs_image_management", False)
                memory_data = routing["memory_data"]
                analysis_result = routing["analysis_result"]
                comparison_result = routing.get("comparison_result")
                compat = routing.get("compatibility")
                tool_message = routing["tool_message"]
                target_image_ids = routing.get("target_image_ids", [])
                
                # If we have memory data, include it in context for VLM
                context_summary = st.session_state.orchestrator.get_context_summary()
                if memory_data and "error" not in memory_data:
                    context_summary += f"\n\nGraph Memory Context:\n{json.dumps(memory_data, indent=2, default=str)}"
                
                # Handle image management requests
                if needs_image_management:
                    # Handle image switching, listing, etc.
                    session_images = st.session_state.orchestrator.get_session_image_ids()
                    if len(session_images) > 1:
                        response = f"Session has {len(session_images)} images:\n"
                        for img_id in session_images:
                            meta = st.session_state.orchestrator.get_session_image_metadata(img_id)
                            active = " (ACTIVE)" if img_id == st.session_state.orchestrator.context.current_image_id else ""
                            response += f"• {meta.get('file_name', img_id[:8])}{active}\n"
                        response += "\nTo switch images, click on the image selector above or ask me to switch to a specific image."
                    else:
                        response = "Only one image in this session. Upload another image to enable multi-image operations."
                    
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    st.session_state.orchestrator.update_context(assistant_response=response)
                    st.session_state.processing = False
                    st.rerun()
                    return
                
                # Handle comparison requests
                if needs_comparison and comparison_result:
                    # We have a comparison result - display it
                    comp = comparison_result
                    stats_comp = comp.get("statistics_comparison", {})
                    
                    response = f"## {comp.get('analysis_type', 'Analysis')} Comparison\n\n"
                    response += f"**Image 1:** {comp.get('image_1', {}).get('name', 'Unknown')} (Analysis ID: {comp.get('image_1', {}).get('analysis_id', 'N/A')[:8]}...)\n"
                    response += f"**Image 2:** {comp.get('image_2', {}).get('name', 'Unknown')} (Analysis ID: {comp.get('image_2', {}).get('analysis_id', 'N/A')[:8]}...)\n\n"
                    
                    if stats_comp:
                        response += "**Statistics Comparison:**\n"
                        for key, vals in stats_comp.items():
                            if vals.get("difference") is not None:
                                diff = vals["difference"]
                                pct = vals.get("percent_change")
                                response += f"• {key}: Image 1={vals['image_1']:.4f}, Image 2={vals['image_2']:.4f}, Δ={diff:+.4f}"
                                if pct is not None:
                                    response += f" ({pct:+.1f}%)"
                                response += "\n"
                    
                    # Band mapping comparison
                    band_mapping = comp.get("band_mapping", {})
                    if band_mapping:
                        response += "\n**Band Mapping Comparison:**\n"
                        for img_key in ["image_1", "image_2"]:
                            bm_list = band_mapping.get(img_key, [])
                            if bm_list:
                                img_name = comp.get(img_key, {}).get("name", img_key)
                                response += f"{img_name}:\n"
                                for bm in bm_list:
                                    response += f"  • {bm['role']}: Band {bm['band_index']+1} ({bm['band_name']}) [conf: {bm['confidence']:.1f}]\n"
                    
                    # Compatibility info
                    if compat:
                        if compat.get("warnings"):
                            response += "\n⚠️ **Compatibility Warnings:**\n"
                            for w in compat["warnings"]:
                                response += f"• {w}\n"
                        if compat.get("issues"):
                            response += "\n❌ **Compatibility Issues:**\n"
                            for i in compat["issues"]:
                                response += f"• {i}\n"
                    
                    # Store comparison for visualization
                    if st.session_state.persistence_available and st.session_state.session_id:
                        # Load both images for comparison visualization
                        pass  # Could be enhanced later
                    
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    st.session_state.orchestrator.update_context(assistant_response=response)
                    st.session_state.processing = False
                    st.rerun()
                    return
                
                # Check if we need to run a new analysis
                can_use_tool = False
                new_analysis_result = None
                
                if needs_analysis and st.session_state.persistence_available and st.session_state.session_id:
                    # Execute analysis with full provenance and persistence
                    image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                    
                    # Select the appropriate tool
                    if intent.suggested_tool == "ndvi":
                        analysis_type = AnalysisType.NDVI
                    elif intent.suggested_tool == "ndwi":
                        analysis_type = AnalysisType.NDWI
                    elif intent.suggested_tool == "evi":
                        analysis_type = AnalysisType.EVI
                    elif intent.suggested_tool == "savi":
                        analysis_type = AnalysisType.SAVI
                    elif intent.suggested_tool == "vari":
                        analysis_type = AnalysisType.VARI
                    elif intent.suggested_tool == "ndbi":
                        analysis_type = AnalysisType.NDBI
                    elif intent.suggested_tool == "ndsi":
                        analysis_type = AnalysisType.NDSI
                    else:
                        analysis_type = None
                    
                    if analysis_type:
                        # Get tool from registry
                        registry = get_tool_registry()
                        tool = registry.get_tool(intent.suggested_tool)
                        
                        if tool:
                            # Define tool execution function
                            def execute_tool(img_data, meta, params):
                                return tool.execute(img_data, meta, st.session_state.orchestrator.get_spectral_profile(meta), params)
                            
                            parameters = AnalysisParameters(
                                custom_params={"nodata": meta.get("nodata")} if (meta := st.session_state.current_metadata) else {}
                            )
                            
                            # Use full-band data for scientific analysis
                            analysis_image_data = st.session_state.get("current_image_full", st.session_state.current_image)
                            
                            new_analysis_result = st.session_state.session_service.execute_and_persist_analysis(
                                session_id=st.session_state.session_id,
                                image_id=image_id,
                                image_data=analysis_image_data,
                                metadata=st.session_state.current_metadata,
                                analysis_type=analysis_type,
                                tool_name=intent.suggested_tool,
                                tool_execute_fn=execute_tool,
                                parameters=parameters,
                            )
                            
                            if new_analysis_result.is_successful():
                                can_use_tool = True
                                analysis_result = new_analysis_result
                                # Create visualization for UI
                                viz_artifact = analysis_result.get_visualization_artifact()
                                if viz_artifact:
                                    # Download and display
                                    try:
                                        viz_bytes = st.session_state.session_service.storage.download_artifact(viz_artifact.storage_path)
                                        from PIL import Image
                                        import io
                                        pil_img = Image.open(io.BytesIO(viz_bytes))
                                        st.session_state.analysis_layer = np.array(pil_img)
                                    except Exception:
                                        pass
                
                # Prepare response
                if can_use_tool and analysis_result:
                    # Tool executed successfully - format result for VLM
                    tool_summary = analysis_result.get_summary_for_vlm()
                    
                    # Prepare enhanced prompt with tool results for VLM
                    enhanced_prompt = (
                        f"{context_summary}\n\n"
                        f"User Question: {user_question}\n\n"
                        f"Scientific Analysis Result:\n{tool_summary}\n\n"
                        f"Please explain this {analysis_result.index_type} analysis result to the user. "
                        f"Reference the actual computed statistics and their scientific meaning. "
                        f"Do not fabricate values - only reference what is provided in the analysis result."
                    )
                    
                    # Get VLM explanation of the actual computed result
                    response = st.session_state.vlm_engine.analyze(
                        st.session_state.current_image,
                        enhanced_prompt,
                        st.session_state.chat_history[:-1]
                    )
                    
                    # Format response with tool info
                    response = (
                        f"[{analysis_result.index_type} Analysis Completed]\n\n"
                        f"**AI Explanation:**\n{response}"
                    )
                    
                    # Store analysis result in orchestrator context
                    st.session_state.orchestrator.update_context(analysis_result=analysis_result)
                    
                else:
                    # No tool available or tool failed - use VLM directly
                    enhanced_prompt = f"{context_summary}\n\nUser Question: {user_question}"
                    
                    if needs_analysis and not can_use_tool:
                        # Tool was needed but couldn't run - inform user
                        if tool_message:
                            enhanced_prompt += f"\n\nNote: {tool_message}"
                    
                    if needs_memory and memory_data:
                        enhanced_prompt += f"\n\nGraph Memory Context:\n{json.dumps(memory_data, indent=2, default=str)}"
                    
                    response = st.session_state.vlm_engine.analyze(
                        st.session_state.current_image,
                        enhanced_prompt,
                        st.session_state.chat_history[:-1]
                    )
                    
                    if response.startswith("Error") or response.startswith("VLM not configured"):
                        raise RuntimeError(response)
                    
                    if needs_analysis and not can_use_tool and tool_message:
                        response = f"[{tool_message}]\n\n{response}"
                
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                st.session_state.orchestrator.update_context(assistant_response=response)
                
                # Persist assistant message to database
                if st.session_state.persistence_available and st.session_state.session_id:
                    try:
                        image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                        tool_msg = None
                        if needs_analysis and not can_use_tool:
                            tool_msg = tool_message
                        st.session_state.session_service.add_assistant_message(
                            session_id=st.session_state.session_id,
                            content=response,
                            image_id=image_id,
                            intent_type=intent.type.value,
                            tool_message=tool_msg
                        )
                    except Exception as e:
                        st.warning(f"Could not save response: {e}")
            
            except Exception as e:
                error_msg = f"❌ Analysis failed: {str(e)}"
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
                
                # Persist error message
                if st.session_state.persistence_available and st.session_state.session_id:
                    try:
                        image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                        st.session_state.session_service.add_assistant_message(
                            session_id=st.session_state.session_id,
                            content=error_msg,
                            image_id=image_id,
                            intent_type="error"
                        )
                    except Exception:
                        pass
        
        st.session_state.processing = False
        st.rerun()


def render_example_prompts():
    """Render example prompt buttons."""
    examples = [
        "Describe this satellite image",
        "What are the major features visible?",
        "Where does vegetation appear to be concentrated?",
        "Are there any visible water bodies?",
        "Which areas appear to be urban or built-up?",
        "What type of land cover can you identify?",
    ]
    
    st.markdown("**Example Questions:**")
    cols = st.columns(3)
    for i, example in enumerate(examples):
        with cols[i % 3]:
            if st.button(example, use_container_width=True, disabled=st.session_state.processing or st.session_state.current_image is None):
                st.session_state.chat_history.append({"role": "user", "content": example})
                st.session_state.orchestrator.update_context(user_message=example)
                
                # Persist user message to database
                if st.session_state.persistence_available and st.session_state.session_id:
                    try:
                        image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                        intent = st.session_state.orchestrator.classify_intent(example, st.session_state.current_metadata)
                        st.session_state.session_service.add_user_message(
                            session_id=st.session_state.session_id,
                            content=example,
                            image_id=image_id,
                            intent_type=intent.type.value
                        )
                    except Exception as e:
                        st.warning(f"Could not save message: {e}")
                
                st.session_state.processing = True
                st.rerun()
    
    # Scientific analysis buttons (only show if image has appropriate bands)
    if st.session_state.current_metadata:
        spectral_profile = st.session_state.orchestrator.get_spectral_profile(st.session_state.current_metadata)
        
        # Check capabilities for all supported analyses
        registry = get_tool_registry()
        available_tools = registry.list_tools()
        
        can_analyze = {}
        for tool_info in available_tools:
            tool_name = tool_info["name"]
            required_roles = tool_info["required_roles"]
            can_run = all(spectral_profile.has_role(SpectralRole(r)) for r in required_roles)
            can_analyze[tool_name] = can_run
        
        # Show available analyses - use tool metadata from available_tools
        available = [(tool_info["name"], tool_info) for tool_info in available_tools if can_analyze.get(tool_info["name"], False)]
        if available:
            st.markdown("**Scientific Analysis:**")
            cols = st.columns(min(len(available), 4))
            for i, (tool_name, tool_info) in enumerate(available):
                with cols[i % 4]:
                    if st.button(f"Calculate {tool_info['index_name']}", use_container_width=True, 
                                disabled=st.session_state.processing or st.session_state.current_image is None,
                                help=tool_info["description"]):
                        st.session_state.chat_history.append({"role": "user", "content": f"Calculate {tool_info['index_name']}"})
                        st.session_state.orchestrator.update_context(user_message=f"Calculate {tool_info['index_name']}")
                        if st.session_state.persistence_available and st.session_state.session_id:
                            try:
                                image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                                intent = st.session_state.orchestrator.classify_intent(f"Calculate {tool_info['index_name']}", st.session_state.current_metadata)
                                st.session_state.session_service.add_user_message(
                                    session_id=st.session_state.session_id,
                                    content=f"Calculate {tool_info['index_name']}",
                                    image_id=image_id,
                                    intent_type=intent.type.value
                                )
                            except Exception as e:
                                st.warning(f"Could not save message: {e}")
                        st.session_state.processing = True
                        st.rerun()
        
        # Multi-image comparison button
        session_images = st.session_state.orchestrator.get_session_image_ids()
        if len(session_images) >= 2:
            st.markdown("**Multi-Image Analysis:**")
            cols = st.columns(2)
            with cols[0]:
                if st.button("🔍 Compare Images", use_container_width=True, disabled=st.session_state.processing):
                    # Create a comparison prompt using the two most recent images
                    prompt = "Compare the vegetation index between the two images"
                    st.session_state.chat_history.append({"role": "user", "content": prompt})
                    st.session_state.orchestrator.update_context(user_message=prompt)
                    if st.session_state.persistence_available and st.session_state.session_id:
                        try:
                            image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                            intent = st.session_state.orchestrator.classify_intent(prompt, st.session_state.current_metadata)
                            st.session_state.session_service.add_user_message(
                                session_id=st.session_state.session_id,
                                content=prompt,
                                image_id=image_id,
                                intent_type=intent.type.value
                            )
                        except Exception as e:
                            st.warning(f"Could not save message: {e}")
                    st.session_state.processing = True
                    st.rerun()
            
            with cols[1]:
                if st.button("📊 List Session Images", use_container_width=True, disabled=st.session_state.processing):
                    prompt = "List all images in this session"
                    st.session_state.chat_history.append({"role": "user", "content": prompt})
                    st.session_state.orchestrator.update_context(user_message=prompt)
                    if st.session_state.persistence_available and st.session_state.session_id:
                        try:
                            image_id = st.session_state.current_image_record["id"] if st.session_state.current_image_record else None
                            intent = st.session_state.orchestrator.classify_intent(prompt, st.session_state.current_metadata)
                            st.session_state.session_service.add_user_message(
                                session_id=st.session_state.session_id,
                                content=prompt,
                                image_id=image_id,
                                intent_type=intent.type.value
                            )
                        except Exception as e:
                            st.warning(f"Could not save message: {e}")
                    st.session_state.processing = True
                    st.rerun()


def render_metrics_panel():
    """Render metrics panel."""
    if st.session_state.current_metadata:
        st.markdown("### 📊 Image Metrics")
        
        meta = st.session_state.current_metadata
        metrics = {
            "Pixels": {"value": f"{meta.get('width', 0) * meta.get('height', 0):,}", "label": "Total Pixels"},
            "Bands": {"value": str(meta.get('band_count', 0)), "label": "Spectral Bands"},
            "Width": {"value": str(meta.get('width', 0)), "label": "Width (px)", "unit": "px"},
            "Height": {"value": str(meta.get('height', 0)), "label": "Height (px)", "unit": "px"},
        }
        
        from visualization import create_metric_cards
        st.markdown(create_metric_cards(metrics), unsafe_allow_html=True)


def render_analysis_results():
    """Render analysis results panel."""
    if not st.session_state.current_metadata:
        return
    
    # Check if there's a recent analysis result in orchestrator context
    last_result = st.session_state.orchestrator.context.last_analysis_result
    if not last_result:
        return
    
    st.markdown("### 🔬 Analysis Results")
    
    if hasattr(last_result, 'index_type'):
        index_type = last_result.index_type
        stats = last_result.statistics
    else:
        # Legacy format
        tool = last_result.get("tool", "analysis")
        stats = last_result.get("statistics", {})
        index_type = last_result.get("index_type", tool.upper())
    
    # Statistics cards
    if stats:
        cols = st.columns(4)
        with cols[0]:
            st.metric("Mean", f"{stats.get('mean', 0):.4f}" if stats.get('mean') is not None else "N/A")
        with cols[1]:
            st.metric("Std Dev", f"{stats.get('std', 0):.4f}" if stats.get('std') is not None else "N/A")
        with cols[2]:
            min_val = stats.get('min')
            max_val = stats.get('max')
            if min_val is not None and max_val is not None:
                st.metric("Range", f"{min_val:.4f} – {max_val:.4f}")
            else:
                st.metric("Range", "N/A")
        with cols[3]:
            valid = stats.get('valid_pixel_count', 0)
            total = stats.get('total_pixels', 0)
            st.metric("Valid Pixels", f"{valid:,} / {total:,}")
    
    # Classification breakdown
    if stats:
        veg = stats.get("vegetation_percentage")
        water = stats.get("water_percentage")
        bare = stats.get("bare_percentage")
        
        if any(v is not None for v in [veg, water, bare]):
            st.markdown("**Classification Breakdown**")
            cols = st.columns(3)
            with cols[0]:
                if veg is not None:
                    st.metric("Vegetation", f"{veg:.1f}%")
            with cols[1]:
                if water is not None:
                    st.metric("Water", f"{water:.1f}%")
            with cols[2]:
                if bare is not None:
                    st.metric("Bare/Other", f"{bare:.1f}%")
    
    # Legend for visualization
    if st.session_state.analysis_layer is not None:
        st.markdown("**Visualization Legend**")
        if index_type == "NDVI":
            st.markdown("""
            - **Red/Brown** (≤ 0): Water, bare soil, built-up
            - **Yellow** (0 – 0.3): Sparse vegetation, bare soil
            - **Light Green** (0.3 – 0.5): Moderate vegetation
            - **Dark Green** (> 0.5): Dense vegetation
            """)
        elif "NDWI" in str(index_type):
            st.markdown("""
            - **Blue** (> 0): Water bodies
            - **Green/Yellow** (–0.2 – 0): Moist vegetation, wetlands
            - **Brown/Red** (< –0.2): Dry soil, built-up
            """)


def render_past_analyses():
    """Render past analyses for current session."""
    if not st.session_state.persistence_available or not st.session_state.session_id:
        return
    
    analyses = st.session_state.session_service.get_analysis_results_by_session(st.session_state.session_id)
    if not analyses:
        return
    
    st.markdown("### 📜 Past Analyses")
    for analysis in analyses:
        with st.expander(f"{analysis.index_type} - {analysis.created_at.strftime('%Y-%m-%d %H:%M')}"):
            st.write(f"**Status:** {analysis.status.value}")
            st.write(f"**Tool:** {analysis.tool_name} v{analysis.tool_version}")
            if analysis.processing_time_ms:
                st.write(f"**Processing Time:** {analysis.processing_time_ms} ms")
            
            if analysis.statistics.valid_pixel_count > 0:
                st.write(f"**Valid Pixels:** {analysis.statistics.valid_pixel_count:,} / {analysis.statistics.total_pixels:,}")
                if analysis.statistics.mean is not None:
                    st.write(f"**Mean:** {analysis.statistics.mean:.4f}")
                    st.write(f"**Range:** {analysis.statistics.min:.4f} – {analysis.statistics.max:.4f}")
            
            if analysis.source_band_mapping:
                st.write("**Band Mapping:**")
                for bm in analysis.source_band_mapping:
                    st.write(f"  • {bm.role}: Band {bm.band_index + 1} ({bm.band_name}) [conf: {bm.confidence:.1f}]")
            
            if analysis.artifacts:
                st.write("**Artifacts:**")
                for art in analysis.artifacts:
                    st.write(f"  • {art.artifact_type} ({art.format}): {art.description}")


def load_session(session_id: str):
    """Load an existing session from Supabase."""
    if not st.session_state.persistence_available:
        return
    
    try:
        session_service = st.session_state.session_service
        
        # Get session
        session = session_service.get_session(session_id)
        if not session:
            st.error("Session not found")
            return
        
        # Get latest image for session
        image_record = session_service.get_session_image(session_id)
        if not image_record:
            st.error("No image found for session")
            return
        
        # Load image from storage
        image_data, preview = session_service.load_image_from_storage(image_record["storage_path"])
        
        # For GeoTIFF, also load all bands for scientific analysis
        if image_record.get("file_type") == "GeoTIFF":
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(image_record["storage_path"]).suffix) as tmp:
                    file_data = session_service.storage.download_image(image_record["storage_path"])
                    tmp.write(file_data)
                    tmp_path = tmp.name
                
                full_band_data, _ = st.session_state.parser.read_all_bands(tmp_path)
                try:
                    import os
                    os.unlink(tmp_path)
                except:
                    pass
            except Exception:
                full_band_data = image_data
        else:
            full_band_data = image_data
        
        # Get conversation history
        db_messages = session_service.get_conversation_history(session_id)
        chat_history = [
            {"role": msg["role"], "content": msg["content"]} 
            for msg in db_messages
        ]
        
        # Update session state
        st.session_state.session_id = session_id
        st.session_state.current_image_record = image_record
        st.session_state.current_image = image_data
        st.session_state.current_image_full = full_band_data
        st.session_state.image_preview = preview
        st.session_state.current_metadata = build_metadata_from_record(image_record)
        st.session_state.chat_history = chat_history
        st.session_state.orchestrator.reset_context()
        st.session_state.orchestrator.update_context(
            metadata=st.session_state.current_metadata,
            image_data=full_band_data
        )
        # Add conversation history to orchestrator
        for msg in chat_history:
            if msg["role"] == "user":
                st.session_state.orchestrator.update_context(user_message=msg["content"])
            else:
                st.session_state.orchestrator.update_context(assistant_response=msg["content"])
        st.session_state.analysis_layer = None
        st.session_state.view_mode = "original"
        
        st.success(f"Loaded session: {session_id[:8]}...")
        
    except Exception as e:
        st.error(f"Failed to load session: {e}")


def main():
    init_session_state()
    
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #e1e5e9;
        margin-bottom: 1.5rem;
    }
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a1a2e;
        margin: 0;
    }
    .main-subtitle {
        font-size: 1.1rem;
        color: #666;
        margin: 0.5rem 0 0 0;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
    }
    .stChatInput > div {
        border-radius: 12px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="main-header">
        <h1 class="main-title">🛰️ {config.APP_TITLE}</h1>
        <p class="main-subtitle">{config.APP_SUBTITLE}</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        # Session Management
        if st.session_state.persistence_available:
            st.markdown("### 📋 Analysis Sessions")
            
            # Show current session
            if st.session_state.session_id:
                st.caption(f"Active Session: {st.session_state.session_id[:8]}...")
                
                # Load previous sessions
                sessions = st.session_state.session_service.list_sessions(limit=10)
                if len(sessions) > 1:
                    session_options = {f"{s['id'][:8]}... ({s['created_at'][:10]})": s['id'] for s in sessions}
                    selected = st.selectbox(
                        "Load Session",
                        options=list(session_options.keys()),
                        index=0,
                        help="Switch to a previous analysis session"
                    )
                    if st.button("🔄 Switch Session", use_container_width=True):
                        target_session_id = session_options[selected]
                        if target_session_id != st.session_state.session_id:
                            load_session(target_session_id)
                            st.rerun()
            else:
                st.caption("No active session")
            
            st.markdown("---")
        
        st.markdown("### 📁 Data Upload")
        uploaded_file = st.file_uploader(
            "Choose satellite image",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            help="Supported formats: JPG, PNG, GeoTIFF"
        )
        
        if uploaded_file:
            handle_image_upload(uploaded_file)
        
        if st.session_state.current_image is not None:
            if st.button("🔄 New Analysis", use_container_width=True, type="secondary"):
                reset_analysis()
                st.rerun()
            
            render_metadata_panel(st.session_state.current_metadata)
        
        st.markdown("---")
        st.markdown("### ⚙️ System Status")
        vlm_engine = st.session_state.vlm_engine
        is_mock = type(vlm_engine).__name__ == "MockEngine"
        
        if is_mock:
            st.info("ℹ️ Demo Mode (Mock VLM)")
        elif vlm_engine.is_available():
            st.success("✅ VLM Connected")
        else:
            st.warning("⚠️ VLM Not Configured")
        
        if st.session_state.persistence_available:
            st.success("✅ Database Connected")
        else:
            st.warning("⚠️ Database Not Configured")
        
        st.caption(f"Provider: {config.VLM_PROVIDER}")
        st.caption(f"Model: {config.VLM_MODEL}")
        st.caption(f"Engine: {type(vlm_engine).__name__}")
    
    left_col, right_col = st.columns([3, 2], gap="large")
    
    with left_col:
        st.markdown("### 🖼️ Workspace")
        render_image_viewer()
        render_metrics_panel()
        render_analysis_results()
        if st.session_state.persistence_available:
            render_past_analyses()
    
    with right_col:
        render_chat_interface()
        render_example_prompts()


if __name__ == "__main__":
    main()