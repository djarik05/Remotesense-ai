"""Workflow Executor for Phase 5.
Executes multi-step analytical workflows with proper error handling and state management."""
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
import logging
import uuid

from core.nl_intent import (
    AnalyticalWorkflow, WorkflowStep, WorkflowStepType, WorkflowStatus,
    WorkflowExecutionResult, RequestType, AnalysisCapability
)
from core.analysis_result import AnalysisResult, AnalysisStatus, AnalysisType, AnalysisParameters
from core.spectral_bands import DatasetSpectralProfile

if False:  # TYPE_CHECKING
    from core.orchestrator import Orchestrator
    from services.session_service import SessionService
    from services.graph_memory_service import GraphMemoryService
    from tools import get_tool_registry

logger = logging.getLogger(__name__)


@dataclass
class StepExecutionContext:
    """Context passed to step executors."""
    workflow: 'AnalyticalWorkflow'
    step: 'WorkflowStep'
    orchestrator: 'Orchestrator'
    session_id: str
    user_id: str
    session_service: 'SessionService'
    graph_memory_service: 'GraphMemoryService'
    tool_registry: 'AnalysisToolRegistry'
    current_image_data: Any = None
    current_metadata: Dict[str, Any] = field(default_factory=dict)
    current_image_id: str = ""
    session_images: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class WorkflowExecutor:
    """Executes analytical workflows step by step with proper error handling."""
    
    def __init__(self, orchestrator: 'Orchestrator'):
        self.orchestrator = orchestrator
        self._step_executors: Dict[WorkflowStepType, Callable] = {
            WorkflowStepType.VALIDATE_IMAGE: self._execute_validate_image,
            WorkflowStepType.CHECK_SPECTRAL_BANDS: self._execute_check_spectral_bands,
            WorkflowStepType.RETRIEVE_HISTORY: self._execute_retrieve_history,
            WorkflowStepType.CHECK_COMPATIBILITY: self._execute_check_compatibility,
            WorkflowStepType.EXECUTE_ANALYSIS: self._execute_analysis,
            WorkflowStepType.COMPARE_RESULTS: self._execute_compare_results,
            WorkflowStepType.GENERATE_VISUALIZATION: self._execute_generate_visualization,
            WorkflowStepType.RETRIEVE_CONTEXT: self._execute_retrieve_context,
            WorkflowStepType.GENERATE_EXPLANATION: self._execute_generate_explanation,
            WorkflowStepType.GENERATE_REPORT: self._execute_generate_report,
            WorkflowStepType.RETRIEVE_CONTEXT: self._execute_retrieve_context,
        }
    
    def execute_workflow(self, workflow: 'AnalyticalWorkflow', 
                         context: StepExecutionContext) -> WorkflowExecutionResult:
        """Execute a complete workflow and return the result."""
        start_time = time.time()
        workflow.status = WorkflowStatus.RUNNING
        workflow.started_at = datetime.now(timezone.utc)
        
        step_results = []
        scientific_results = []
        
        try:
            while True:
                step = workflow.get_next_pending_step()
                if step is None:
                    break  # No more pending steps
                
                workflow.mark_step_running(step)
                
                # Execute the step
                executor = self._step_executors.get(step.step_type)
                if executor is None:
                    workflow.mark_step_failed(step, f"No executor for step type: {step.step_type}")
                    continue
                
                try:
                    result = executor(step, context)
                    
                    # Check if step execution was successful
                    if result.get("success", False):
                        workflow.mark_step_completed(step, result)
                        step_results.append({
                            "step_type": step.step_type.value,
                            "description": step.description,
                            "status": "completed",
                            "result": result
                        })
                        
                        # Collect scientific results
                        if step.step_type == WorkflowStepType.EXECUTE_ANALYSIS and result.get("success"):
                            scientific_results.append(result)
                    else:
                        # Step execution returned failure
                        error_msg = result.get("error", "Step execution failed")
                        logger.error(f"Step {step.step_type.value} failed: {error_msg}")
                        workflow.mark_step_failed(step, error_msg)
                        step_results.append({
                            "step_type": step.step_type.value,
                            "description": step.description,
                            "status": "failed",
                            "error": error_msg,
                            "result": result
                        })
                    
                except Exception as e:
                    logger.error(f"Step {step.step_type.value} failed: {e}")
                    workflow.mark_step_failed(step, str(e))
                    step_results.append({
                        "step_type": step.step_type.value,
                        "description": step.description,
                        "status": "failed",
                        "error": str(e)
                    })
            
            # Determine overall success
            success = not workflow.has_failed_steps()
            workflow.status = WorkflowStatus.COMPLETED if success else WorkflowStatus.FAILED
            workflow.completed_at = datetime.now(timezone.utc)
            
            # Set error message if workflow failed
            if not success:
                failed_steps = [s for s in workflow.steps if s.status == WorkflowStatus.FAILED]
                if failed_steps:
                    workflow.error = failed_steps[0].error or "Workflow failed"
            
            # Build final result
            if success and scientific_results:
                # Use the last scientific result as primary
                final_result = scientific_results[-1] if scientific_results else None
            else:
                final_result = None
            
            execution_time_ms = int((time.time() - start_time) * 1000)
            
            return WorkflowExecutionResult(
                workflow_id=workflow.workflow_id,
                success=success,
                final_result=final_result,
                error=workflow.error if hasattr(workflow, 'error') else None,
                step_results=step_results,
                execution_time_ms=execution_time_ms,
                scientific_results=scientific_results
            )
            
        except Exception as e:
            logger.error(f"Workflow execution failed: {e}")
            workflow.status = WorkflowStatus.FAILED
            workflow.completed_at = datetime.now(timezone.utc)
            workflow.error = str(e)
            
            return WorkflowExecutionResult(
                workflow_id=workflow.workflow_id,
                success=False,
                error=str(e),
                execution_time_ms=int((time.time() - start_time) * 1000)
            )
    
    # ==================== Step Executors ====================
    
    def _execute_validate_image(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Validate that the current image exists and has valid data."""
        if not context.current_image_data:
            return {"success": False, "error": "No image data available"}
        if not context.current_metadata:
            return {"success": False, "error": "No image metadata available"}
        return {"success": True, "validated": True}
    
    def _execute_check_spectral_bands(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Check if required spectral bands are available for the analysis."""
        capability_name = step.parameters.get("capability")
        if not capability_name:
            return {"success": False, "error": "No capability specified"}
        
        try:
            capability = AnalysisCapability(capability_name)
        except ValueError:
            return {"success": False, "error": f"Unknown capability: {capability_name}"}
        
        # Build spectral profile from current metadata
        spectral_profile = self.orchestrator.get_spectral_profile(context.current_metadata)
        
        # Get tool from registry
        tool_registry = self._get_tool_registry(context)
        tool = tool_registry.get_tool(capability.value)
        
        if not tool:
            return {"success": False, "error": f"Tool not registered for capability: {capability.value}"}
        
        # Validate bands
        validation = tool.validate_bands(
            spectral_profile,
            min_confidence=0.5
        )
        
        return {
            "success": validation["can_proceed"],
            "validation": validation,
            "capability": capability.value,
            "required_roles": [r.value for r in capability.required_roles] if hasattr(capability, 'required_roles') else []
        }
    
    def _execute_retrieve_history(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Retrieve historical analysis results from Graph Memory."""
        capability_name = step.parameters.get("capability")
        target_ids = step.parameters.get("target_image_ids", [])
        
        try:
            graph_service = self._get_graph_memory_service(context)
            if not graph_service.is_available():
                return {"success": False, "error": "Graph Memory not available"}
            
            # If capability specified, find analyses by type
            if capability_name:
                analyses = graph_service.find_analyses_by_type(context.session_id, capability_name)
                
                if not analyses:
                    return {"success": True, "found": False, "message": f"No previous {capability_name} analyses found"}
                
                # Get the most recent completed analysis
                completed_analyses = [a for a in analyses if a.properties.get("status") == "completed"]
                if not completed_analyses:
                    return {"success": True, "found": False, "message": f"No completed {capability_name} analyses found"}
                
                # Get the latest one
                latest = max(completed_analyses, key=lambda a: a.created_at or datetime.min)
                
                # Get the result node
                graph = graph_service.get_graph_for_session(context.session_id)
                result_node = None
                for edge in graph.get_edges_from(latest.id):
                    if edge.edge_type.value == "generated":
                        target = graph.get_node(edge.target_node_id)
                        if target and target.node_type.value == "result":
                            result_node = target
                            break
                
                return {
                    "success": True,
                    "found": True,
                    "analysis": latest.to_dict(),
                    "result": result_node.to_dict() if result_node else None
                }
            
            # If target_image_ids provided, retrieve history for those specific images
            elif target_ids:
                all_histories = {}
                for img_id in target_ids:
                    history = graph_service.get_analysis_history(context.session_id, img_id)
                    all_histories[img_id] = history
                
                return {
                    "success": True,
                    "found": len(all_histories) > 0,
                    "histories": all_histories
                }
            
            else:
                return {"success": False, "error": "No capability or target_image_ids specified for history retrieval"}
                
        except Exception as e:
            return {"success": False, "error": f"History retrieval failed: {str(e)}"}
    
    def _execute_check_compatibility(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Check if two images are compatible for comparison."""
        target_ids = step.parameters.get("target_image_ids", [])
        
        # If no target_ids provided, use first two from session_images
        if len(target_ids) < 2:
            session_image_ids = list(context.session_images.keys())
            if len(session_image_ids) >= 2:
                target_ids = session_image_ids[:2]
            else:
                return {"success": False, "error": "Need at least 2 image IDs for compatibility check"}
        
        image_id_1, image_id_2 = target_ids[0], target_ids[1]
        compatibility = self.orchestrator.check_image_compatibility(image_id_1, image_id_2)
        
        return {
            "success": True,
            "compatibility": compatibility,
            "compatible": compatibility.get("compatible", False)
        }
    
    def _execute_analysis(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Execute the scientific analysis tool."""
        capability_name = step.parameters.get("capability")
        if not capability_name:
            return {"success": False, "error": "No capability specified for analysis"}
        
        try:
            capability = AnalysisCapability(capability_name)
        except ValueError:
            return {"success": False, "error": f"Unknown capability: {capability_name}"}
        
        # Get tool from registry
        tool_registry = self._get_tool_registry(context)
        tool = tool_registry.get_tool(capability.value)
        
        if not tool:
            return {"success": False, "error": f"Tool not registered for capability: {capability.value}"}
        
        # Check if we should execute on multiple images (for comparison)
        target_ids = step.parameters.get("target_image_ids", [])
        if target_ids:
            # Execute on each target image
            results = []
            session_service = self._get_session_service(context)
            
            for img_id in target_ids:
                img_data = context.session_images.get(img_id, {}).get("image_data")
                img_meta = context.session_images.get(img_id, {}).get("metadata")
                
                if not img_data or not img_meta:
                    results.append({"image_id": img_id, "success": False, "error": "Image data or metadata not found"})
                    continue
                
                # Build spectral profile for this image
                spectral_profile = self.orchestrator.get_spectral_profile(img_meta)
                
                try:
                    result_dict, computed_band_mapping = tool.execute(
                        image_data=img_data,
                        metadata=img_meta,
                        spectral_profile=spectral_profile,
                        parameters=AnalysisParameters()
                    )
                    
                    # Persist result if session service is available
                    if session_service and session_service.is_available() and context.session_id:
                        analysis_type = getattr(AnalysisType, capability_name.upper(), AnalysisType.CUSTOM)
                        result = session_service.execute_and_persist_analysis(
                            session_id=context.session_id,
                            image_id=img_id,
                            image_data=img_data,
                            metadata=img_meta,
                            analysis_type=analysis_type,
                            tool_name=capability.value,
                            tool_execute_fn=lambda img, meta, params: tool.execute(img, meta, spectral_profile, params),
                            parameters=AnalysisParameters()
                        )
                    
                    results.append({
                        "image_id": img_id,
                        "success": True,
                        "result": result_dict,
                        "band_mapping": computed_band_mapping
                    })
                    
                except Exception as e:
                    logger.error(f"Analysis execution failed for image {img_id}: {e}")
                    results.append({"image_id": img_id, "success": False, "error": str(e)})
            
            # Check if any succeeded
            success_count = sum(1 for r in results if r.get("success"))
            if success_count > 0:
                return {
                    "success": True,
                    "results": results,
                    "capability": capability.value,
                    "executed_count": success_count
                }
            else:
                return {"success": False, "error": "All image analyses failed", "results": results}
        
        # Single image execution (current image)
        else:
            # Build spectral profile
            spectral_profile = self.orchestrator.get_spectral_profile(context.current_metadata)
            
            # Execute tool
            try:
                result_dict, computed_band_mapping = tool.execute(
                    image_data=context.current_image_data,
                    metadata=context.current_metadata,
                    spectral_profile=spectral_profile,
                    parameters=AnalysisParameters()  # Default parameters
                )
                
                # Persist result if session service is available
                session_service = self._get_session_service(context)
                if session_service and session_service.is_available() and context.session_id and context.current_image_id:
                    # Persist the analysis result
                    analysis_type = getattr(AnalysisType, capability_name.upper(), AnalysisType.CUSTOM)
                    result = session_service.execute_and_persist_analysis(
                        session_id=context.session_id,
                        image_id=context.current_image_id,
                        image_data=context.current_image_data,
                        metadata=context.current_metadata,
                        analysis_type=analysis_type,
                        tool_name=capability.value,
                        tool_execute_fn=lambda img, meta, params: tool.execute(img, meta, spectral_profile, params),
                        parameters=AnalysisParameters()
                    )
                    
                    # Update context with analysis result
                    self.orchestrator.update_context(analysis_result=result)
                
                return {
                    "success": True,
                    "result": result_dict,
                    "band_mapping": computed_band_mapping,
                    "capability": capability.value
                }
            except Exception as e:
                logger.error(f"Analysis execution failed: {e}")
                return {"success": False, "error": f"Analysis failed: {str(e)}"}
    
    def _execute_compare_results(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Compare two analysis results by retrieving them and computing differences."""
        target_ids = step.parameters.get("target_image_ids", [])
        if len(target_ids) < 2:
            return {"success": False, "error": "Need at least 2 image IDs for comparison"}
        
        analysis_type = step.parameters.get("analysis_type", "unknown")
        image_id_1, image_id_2 = target_ids[0], target_ids[1]
        
        try:
            # Get analysis results for both images from Graph Memory
            graph_service = self._get_graph_memory_service(context)
            if not graph_service.is_available():
                return {"success": False, "error": "Graph Memory not available"}
            
            # Find analyses for both images
            analyses_1 = graph_service.find_related_analyses(context.session_id, image_id_1)
            analyses_2 = graph_service.find_related_analyses(context.session_id, image_id_2)
            
            # Filter by analysis type
            target_type = analysis_type if analysis_type != "unknown" else step.parameters.get("capability", "")
            analyses_1 = [a for a in analyses_1 if a.properties.get("analysis_type") == target_type]
            analyses_2 = [a for a in analyses_2 if a.properties.get("analysis_type") == target_type]
            
            if not analyses_1 or not analyses_2:
                return {
                    "success": False, 
                    "error": f"No {target_type} analyses found for one or both images",
                    "image_1_analyses": len(analyses_1),
                    "image_2_analyses": len(analyses_2)
                }
            
            # Get the latest completed analysis for each image
            completed_1 = [a for a in analyses_1 if a.properties.get("status") == "completed"]
            completed_2 = [a for a in analyses_2 if a.properties.get("status") == "completed"]
            
            if not completed_1 or not completed_2:
                return {"success": False, "error": "No completed analyses found for comparison"}
            
            latest_1 = max(completed_1, key=lambda a: a.created_at or datetime.min)
            latest_2 = max(completed_2, key=lambda a: a.created_at or datetime.min)
            
            # Get result nodes for both analyses
            graph = graph_service.get_graph_for_session(context.session_id)
            result_node_1 = None
            result_node_2 = None
            
            for edge in graph.get_edges_from(latest_1.id):
                if edge.edge_type.value == "generated":
                    target = graph.get_node(edge.target_node_id)
                    if target and target.node_type.value == "result":
                        result_node_1 = target
                        break
            
            for edge in graph.get_edges_from(latest_2.id):
                if edge.edge_type.value == "generated":
                    target = graph.get_node(edge.target_node_id)
                    if target and target.node_type.value == "result":
                        result_node_2 = target
                        break
            
            if not result_node_1 or not result_node_2:
                return {"success": False, "error": "Could not find result nodes for both analyses"}
            
            # Extract statistics for comparison
            stats_1 = result_node_1.properties.get("statistics", {})
            stats_2 = result_node_2.properties.get("statistics", {})
            
            # Compute statistics comparison
            stats_comparison = self._compute_statistics_comparison(stats_1, stats_2)
            
            # Extract band mapping for provenance
            band_mapping_1 = result_node_1.properties.get("source_band_mapping", [])
            band_mapping_2 = result_node_2.properties.get("source_band_mapping", [])
            
            # Build image metadata summaries
            meta_1 = context.session_images.get(image_id_1, {}).get("metadata", {})
            meta_2 = context.session_images.get(image_id_2, {}).get("metadata", {})
            
            comparison_result = {
                "success": True,
                "comparison": {
                    "analysis_type": target_type,
                    "analysis_id_1": latest_1.id,
                    "analysis_id_2": latest_2.id,
                    "result_id_1": result_node_1.id,
                    "result_id_2": result_node_2.id,
                    "image_1": {
                        "id": image_id_1,
                        "name": meta_1.get("file_name", image_id_1[:8]),
                        "analysis_id": latest_1.id[:8]
                    },
                    "image_2": {
                        "id": image_id_2,
                        "name": meta_2.get("file_name", image_id_2[:8]),
                        "analysis_id": latest_2.id[:8]
                    },
                    "statistics_comparison": stats_comparison,
                    "band_mapping": {
                        "image_1": band_mapping_1,
                        "image_2": band_mapping_2
                    },
                    "compatibility": context.orchestrator.check_image_compatibility(image_id_1, image_id_2) if hasattr(context.orchestrator, 'check_image_compatibility') else {}
                }
            }
            
            # Persist comparison to Graph Memory if session service available
            if context.session_id and context.graph_memory_service.is_available():
                try:
                    comparison_node = context.graph_memory_service.create_comparison(
                        session_id=context.session_id,
                        result_id_1=result_node_1.entity_id,
                        result_id_2=result_node_2.entity_id,
                        comparison_data={
                            "analysis_type": target_type,
                            "statistics_comparison": stats_comparison,
                            "compatibility": comparison_result["comparison"]["compatibility"],
                            "band_mapping": {"image_1": band_mapping_1, "image_2": band_mapping_2}
                        }
                    )
                    comparison_result["comparison"]["comparison_node_id"] = comparison_node.id
                except Exception as e:
                    logger.warning(f"Could not persist comparison to Graph Memory: {e}")
            
            return comparison_result
            
        except Exception as e:
            logger.error(f"Comparison failed: {e}")
            return {"success": False, "error": f"Comparison failed: {str(e)}"}

    def _compute_statistics_comparison(self, stats_1: Dict[str, Any], stats_2: Dict[str, Any]) -> Dict[str, Any]:
        """Compute differences between two statistics dictionaries."""
        comparison = {}
        
        # Compare numeric statistics
        numeric_keys = ["mean", "min", "max", "median", "std", "p25", "p75"]
        for key in numeric_keys:
            val_1 = stats_1.get(key)
            val_2 = stats_2.get(key)
            if val_1 is not None and val_2 is not None:
                diff = val_2 - val_1
                pct_change = (diff / abs(val_1) * 100) if val_1 != 0 else None
                comparison[key] = {
                    "image_1": val_1,
                    "image_2": val_2,
                    "difference": diff,
                    "percent_change": pct_change
                }
        
        # Compare classification percentages
        classification_keys = [
            "vegetation_percentage", "water_percentage", "bare_percentage",
            "built_up_percentage", "snow_ice_percentage"
        ]
        for key in classification_keys:
            val_1 = stats_1.get(key)
            val_2 = stats_2.get(key)
            if val_1 is not None and val_2 is not None:
                diff = val_2 - val_1
                comparison[key] = {
                    "image_1": val_1,
                    "image_2": val_2,
                    "difference": diff
                }
        
        return comparison
    
    def _execute_generate_visualization(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Generate visualization for the latest analysis result."""
        # This would typically download the visualization artifact from storage
        # and return it for display
        return {
            "success": True,
            "visualization_available": True,
            "message": "Visualization generated (implementation depends on artifact retrieval)"
        }
    
    def _execute_retrieve_context(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Retrieve context for report generation or explanation."""
        return {
            "success": True,
            "context": {
                "current_image": context.current_metadata,
                "session_images": context.session_images,
                "current_analysis": context.orchestrator.context.last_analysis_result.to_dict() if context.orchestrator.context.last_analysis_result else None
            }
        }
    
    def _execute_generate_explanation(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Generate natural language explanation using VLM with structured context."""
        # Get the latest analysis result
        analysis_result = context.orchestrator.context.last_analysis_result
        if not analysis_result:
            return {"success": False, "error": "No analysis result available for explanation"}
        
        # Get structured summary for VLM
        summary = analysis_result.get_summary_for_vlm()
        
        # Build context for VLM
        context_summary = context.orchestrator.get_context_summary()
        if step.parameters.get("include_history"):
            # Add historical context if requested
            pass
        
        # The actual VLM call happens in the app.py layer
        # Here we just return the structured context for the VLM
        return {
            "success": True,
            "vlm_context": {
                "analysis_summary": summary,
                "context_summary": context_summary,
                "question": step.parameters.get("question", "Explain this analysis result")
            }
        }
    
    def _execute_generate_report(self, step: WorkflowStep, context: StepExecutionContext) -> Dict[str, Any]:
        """Generate a structured analysis report."""
        # Retrieve analysis results and metadata
        analysis_result = context.orchestrator.context.last_analysis_result
        
        if not analysis_result:
            return {"success": False, "error": "No analysis result available for report"}
        
        # Build report structure
        report = {
            "title": f"{analysis_result.index_type} Analysis Report",
            "analysis_id": analysis_result.id,
            "session_id": analysis_result.session_id,
            "image_id": analysis_result.image_id,
            "tool": f"{analysis_result.tool_name} v{analysis_result.tool_version}",
            "status": analysis_result.status.value,
            "processing_time_ms": analysis_result.processing_time_ms,
            "band_mapping": [bm.to_dict() for bm in analysis_result.source_band_mapping],
            "statistics": analysis_result.statistics.to_dict(),
            "artifacts": [a.to_dict() for a in analysis_result.artifacts],
            "scientific_limitations": analysis_result._get_scientific_limitations(),
            "generated_at": datetime.now(timezone.utc).isoformat()
        }
        
        return {
            "success": True,
            "report": report
        }
    
    # Helper methods
    def _get_tool_registry(self, context: StepExecutionContext):
        from tools import get_tool_registry
        return get_tool_registry()
    
    def _get_session_service(self, context: StepExecutionContext):
        from services import get_session_service
        return get_session_service()
    
    def _get_graph_memory_service(self, context: StepExecutionContext):
        from services import get_graph_memory_service
        return get_graph_memory_service()