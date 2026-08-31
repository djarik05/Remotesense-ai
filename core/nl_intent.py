"""Natural Language Intent Understanding for Phase 5 & 6.
Structured request/response models for analytical workflow orchestration."""
from typing import Dict, Any, List, Optional, Literal, Union
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING
import re
import uuid

if TYPE_CHECKING:
    from core.orchestrator import Orchestrator
    from services.session_service import SessionService


class RequestType(Enum):
    """Types of structured analytical requests."""
    SCIENTIFIC_ANALYSIS = "scientific_analysis"
    IMAGE_COMPARISON = "image_comparison"
    HISTORICAL_RETRIEVAL = "historical_retrieval"
    VISUALIZATION_REQUEST = "visualization_request"
    METADATA_INSPECTION = "metadata_inspection"
    REPORT_GENERATION = "report_generation"
    IMAGE_MANAGEMENT = "image_management"
    CONTEXT_RESOLUTION = "context_resolution"
    GENERAL_QUESTION = "general_question"


class AnalysisCapability(Enum):
    """Supported analytical capabilities with their tool names."""
    NDVI = "ndvi"
    NDWI = "ndwi"
    MNDWI = "mndwi"
    EVI = "evi"
    SAVI = "savi"
    VARI = "vari"
    NDBI = "ndbi"
    NDSI = "ndsi"

    @classmethod
    def all(cls) -> List[str]:
        return [c.value for c in cls]

    @classmethod
    def from_tool_name(cls, tool_name: str) -> Optional["AnalysisCapability"]:
        try:
            return cls(tool_name.lower())
        except ValueError:
            return None


class WorkflowStepType(Enum):
    """Types of workflow steps in a multi-step analytical workflow."""
    VALIDATE_IMAGE = "validate_image"
    CHECK_SPECTRAL_BANDS = "check_spectral_bands"
    RETRIEVE_HISTORY = "retrieve_history"
    CHECK_COMPATIBILITY = "check_compatibility"
    EXECUTE_ANALYSIS = "execute_analysis"
    COMPARE_RESULTS = "compare_results"
    GENERATE_VISUALIZATION = "generate_visualization"
    RETRIEVE_CONTEXT = "retrieve_context"
    GENERATE_EXPLANATION = "generate_explanation"
    GENERATE_REPORT = "generate_report"


class WorkflowStatus(Enum):
    """Status of a workflow execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


@dataclass
class WorkflowStep:
    """A single step in an analytical workflow."""
    step_type: WorkflowStepType
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    status: WorkflowStatus = WorkflowStatus.PENDING
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


@dataclass
class AnalyticalWorkflow:
    """A multi-step analytical workflow."""
    workflow_id: str
    request_type: RequestType
    steps: List[WorkflowStep] = field(default_factory=list)
    status: WorkflowStatus = WorkflowStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    final_result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def add_step(self, step_type: WorkflowStepType, description: str,
                 parameters: Dict[str, Any] = None) -> WorkflowStep:
        step = WorkflowStep(
            step_type=step_type,
            description=description,
            parameters=parameters or {}
        )
        self.steps.append(step)
        return step

    def get_next_pending_step(self) -> Optional[WorkflowStep]:
        for step in self.steps:
            if step.status == WorkflowStatus.PENDING:
                return step
        return None

    def mark_step_running(self, step: WorkflowStep):
        step.status = WorkflowStatus.RUNNING
        step.started_at = datetime.now(timezone.utc)

    def mark_step_completed(self, step: WorkflowStep, result: Dict[str, Any]):
        step.status = WorkflowStatus.COMPLETED
        step.completed_at = datetime.now(timezone.utc)
        step.result = result

    def mark_step_failed(self, step: WorkflowStep, error: str):
        step.status = WorkflowStatus.FAILED
        step.completed_at = datetime.now(timezone.utc)
        step.error = error

    def all_steps_completed(self) -> bool:
        return all(s.status in (WorkflowStatus.COMPLETED, WorkflowStatus.FAILED) for s in self.steps)

    def has_failed_steps(self) -> bool:
        return any(s.status == WorkflowStatus.FAILED for s in self.steps)


@dataclass
class StructuredAnalyticalRequest:
    """Structured representation of an analytical request parsed from natural language."""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    request_type: RequestType = RequestType.GENERAL_QUESTION
    original_query: str = ""
    parsed_intent: str = ""
    target_capability: Optional[AnalysisCapability] = None
    target_image_ids: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    requires_scientific_computation: bool = False
    requires_historical_context: bool = False
    requires_comparison: bool = False
    requires_visualization: bool = False
    requires_report: bool = False
    context_references: List[str] = field(default_factory=list)  # References to previous results/images
    confidence: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_workflow(self) -> 'AnalyticalWorkflow':
        """Convert this request into an executable workflow."""
        from uuid import uuid4
        workflow = AnalyticalWorkflow(
            workflow_id=str(uuid4()),
            request_type=self.request_type
        )

        # Build workflow steps based on request type
        if self.request_type == RequestType.SCIENTIFIC_ANALYSIS:
            workflow.add_step(WorkflowStepType.VALIDATE_IMAGE, "Validate image data and metadata")
            workflow.add_step(WorkflowStepType.CHECK_SPECTRAL_BANDS,
                             f"Verify required spectral bands for {self.target_capability.value}",
                             {"capability": self.target_capability.value if self.target_capability else None})
            workflow.add_step(WorkflowStepType.EXECUTE_ANALYSIS,
                             f"Execute {self.target_capability.value if self.target_capability else 'analysis'} computation",
                             {"capability": self.target_capability.value if self.target_capability else None})
            workflow.add_step(WorkflowStepType.GENERATE_VISUALIZATION,
                             "Generate visualization of analysis result")
            workflow.add_step(WorkflowStepType.GENERATE_EXPLANATION,
                             "Generate natural language explanation of results")

        elif self.request_type == RequestType.IMAGE_COMPARISON:
            workflow.add_step(WorkflowStepType.VALIDATE_IMAGE, "Validate both images exist in session")
            workflow.add_step(WorkflowStepType.CHECK_SPECTRAL_BANDS,
                             f"Verify required spectral bands for {self.target_capability.value} on both images",
                             {"capability": self.target_capability.value if self.target_capability else None, "image_ids": self.target_image_ids})
            workflow.add_step(WorkflowStepType.CHECK_COMPATIBILITY,
                             "Check image compatibility for comparison")
            workflow.add_step(WorkflowStepType.RETRIEVE_HISTORY,
                             "Retrieve existing analysis results for both images",
                             {"target_image_ids": self.target_image_ids})
            workflow.add_step(WorkflowStepType.EXECUTE_ANALYSIS,
                             f"Execute {self.target_capability.value if self.target_capability else 'analysis'} computation on both images",
                             {"capability": self.target_capability.value if self.target_capability else None, "image_ids": self.target_image_ids})
            workflow.add_step(WorkflowStepType.COMPARE_RESULTS,
                             "Compare analysis results between images",
                             {"target_image_ids": self.target_image_ids})
            workflow.add_step(WorkflowStepType.GENERATE_VISUALIZATION,
                             "Generate comparison visualization")
            workflow.add_step(WorkflowStepType.GENERATE_EXPLANATION,
                             "Generate natural language explanation of comparison")

        elif self.request_type == RequestType.HISTORICAL_RETRIEVAL:
            workflow.add_step(WorkflowStepType.RETRIEVE_HISTORY,
                             "Retrieve historical analysis from Graph Memory",
                             {"capability": self.target_capability.value if self.target_capability else None})
            workflow.add_step(WorkflowStepType.GENERATE_EXPLANATION,
                             "Generate natural language summary of historical results")

        elif self.request_type == RequestType.VISUALIZATION_REQUEST:
            workflow.add_step(WorkflowStepType.RETRIEVE_CONTEXT,
                             "Retrieve analysis result for visualization")
            workflow.add_step(WorkflowStepType.GENERATE_VISUALIZATION,
                             "Generate requested visualization")

        elif self.request_type == RequestType.REPORT_GENERATION:
            workflow.add_step(WorkflowStepType.RETRIEVE_CONTEXT,
                             "Retrieve analysis results and metadata for report")
            workflow.add_step(WorkflowStepType.GENERATE_REPORT,
                             "Generate structured analysis report")

        elif self.request_type == RequestType.CONTEXT_RESOLUTION:
            workflow.add_step(WorkflowStepType.RETRIEVE_CONTEXT,
                             "Resolve contextual references in query")

        elif self.request_type == RequestType.IMAGE_MANAGEMENT:
            workflow.add_step(WorkflowStepType.VALIDATE_IMAGE,
                             "Validate image management request")

        return workflow


@dataclass
class WorkflowExecutionResult:
      """Result of a workflow execution."""
      workflow_id: str
      success: bool
      final_result: Optional[Dict[str, Any]] = None
      error: Optional[str] = None
      step_results: List[Dict[str, Any]] = field(default_factory=list)
      execution_time_ms: int = 0
      scientific_results: List[Dict[str, Any]] = field(default_factory=list)


# ==================== Phase 6: Analysis Planner ====================

class TemporalReference(Enum):
    """Types of temporal references in queries."""
    CURRENT = "current"
    PREVIOUS = "previous"
    LAST = "last"
    FIRST = "first"
    SPECIFIC = "specific"
    ALL = "all"


@dataclass
class ResolvedImageReference:
    """A resolved image reference from a temporal query."""
    image_id: str
    reference_type: TemporalReference
    metadata: Dict[str, Any]
    confidence: float


class AnalysisPlanner:
    """
    Phase 6 Analysis Planner.

    Translates natural language analytical requests into structured,
    executable workflows. Does not perform scientific calculations itself -
    only plans the sequence of operations using existing tools and workflows.
    """

    def __init__(self, orchestrator: 'Orchestrator' = None, session_service: 'SessionService' = None):
        self.orchestrator = orchestrator
        self.session_service = session_service

        # Keywords for detecting analytical request types
        self.comparison_keywords = [
            "compare", "comparison", "difference", "change", "versus", "vs",
            "between", "relative", "how does", "compared to", "temporal",
            "time series", "before after", "change detection"
        ]

        self.temporal_keywords = {
            TemporalReference.PREVIOUS: ["previous", "prior", "earlier", "before"],
            TemporalReference.LAST: ["last", "latest", "most recent", "recent"],
            TemporalReference.FIRST: ["first", "initial", "original", "earliest"],
            TemporalReference.ALL: ["all", "every", "each", "both"],
        }

        self.analysis_capability_keywords = {
            AnalysisCapability.NDVI: ["ndvi", "vegetation", "vegetation index", "plant health", "greenness", "green"],
            AnalysisCapability.NDWI: ["ndwi", "water", "water body", "water index", "moisture"],
            AnalysisCapability.MNDWI: ["mndwi", "modified water", "better water"],
            AnalysisCapability.EVI: ["evi", "enhanced vegetation"],
            AnalysisCapability.SAVI: ["savi", "soil adjusted"],
            AnalysisCapability.VARI: ["vari", "visible atmospherically resistant"],
            AnalysisCapability.NDBI: ["ndbi", "built-up", "built up", "urban", "building"],
            AnalysisCapability.NDSI: ["ndsi", "snow", "ice", "snow index"],
        }

        self.visualization_keywords = [
            "visualize", "visualization", "display", "map", "plot",
            "chart", "graph", "overlay", "render", "create map", "generate map"
        ]

        self.historical_keywords = [
            "history", "historical", "past analyses", "previous analyses", "last time",
            "what was", "retrieve", "recall", "remember", "stats", "statistics", "summary"
        ]

        self.report_keywords = [
            "report", "generate report", "create report", "analysis report",
            "detailed report", "full report"
        ]

    def parse_natural_language_request(
        self,
        query: str,
        session_id: str = None,
        user_id: str = None,
        current_image_id: str = None,
        session_images: Dict[str, Dict[str, Any]] = None
    ) -> StructuredAnalyticalRequest:
        """
        Parse a natural language query into a StructuredAnalyticalRequest.

        This is the main entry point for Phase 6 - it analyzes the query,
        resolves image references, determines the analytical capability needed,
        and creates a structured request that can be converted to a workflow.
        """
        query_lower = query.lower()
        request = StructuredAnalyticalRequest(original_query=query)

        # 1. Determine request type
        request.request_type = self._classify_request_type(query_lower)

        # 2. Determine target capability (which index to compute)
        request.target_capability = self._identify_capability(query_lower)

        # 3. Resolve image references (temporal: "previous", "last", etc.)
        if session_images:
            request.target_image_ids = self._resolve_image_references(
                query_lower, session_images, current_image_id, request.request_type
            )

        # 4. Set flags based on request type and query
        request.requires_scientific_computation = self._requires_scientific_computation(request.request_type, query_lower)
        request.requires_historical_context = self._requires_historical_context(query_lower)
        request.requires_comparison = self._requires_comparison(request.request_type, query_lower)
        request.requires_visualization = self._requires_visualization(query_lower)
        request.requires_report = self._requires_report(query_lower)

        # 5. Extract any explicit parameters
        request.parameters = self._extract_parameters(query_lower, request.target_capability)

        # 6. Set confidence based on how well we understood the query
        request.confidence = self._calculate_confidence(request, query_lower)

        # 7. Set parsed intent summary
        request.parsed_intent = self._generate_parsed_intent(request)

        return request

    def _classify_request_type(self, query: str) -> RequestType:
        """Classify the high-level request type."""
        # Check for image management FIRST (specific commands)
        mgmt_keywords = ["switch", "change image", "other image", "next image", "list images", "select image", "active image"]
        if any(kw in query for kw in mgmt_keywords):
            return RequestType.IMAGE_MANAGEMENT

        # Check for comparison
        if any(kw in query for kw in self.comparison_keywords):
            return RequestType.IMAGE_COMPARISON

        # Check for report generation
        if any(kw in query for kw in self.report_keywords):
            return RequestType.REPORT_GENERATION

        # Check for visualization
        if any(kw in query for kw in self.visualization_keywords):
            return RequestType.VISUALIZATION_REQUEST

        # Check for metadata inspection
        meta_keywords = ["metadata", "information", "properties", "details", "specs", "resolution", "crs", "band", "acquisition"]
        if any(kw in query for kw in meta_keywords):
            return RequestType.METADATA_INSPECTION

        # Check for historical retrieval (more specific keywords)
        historical_specific = ["history", "historical", "past analyses", "previous analyses", "last time", "what was", "recall", "remember", "stats", "statistics", "summary"]
        if any(kw in query for kw in historical_specific):
            return RequestType.HISTORICAL_RETRIEVAL

        # Check for scientific analysis capability
        if any(any(kw in query for kw in kws) for kws in self.analysis_capability_keywords.values()):
            return RequestType.SCIENTIFIC_ANALYSIS

        return RequestType.GENERAL_QUESTION

    def _identify_capability(self, query: str) -> Optional[AnalysisCapability]:
        """Identify which analysis capability is needed from the query."""
        best_match = None
        best_score = 0

        for capability, keywords in self.analysis_capability_keywords.items():
            score = sum(1 for kw in keywords if kw in query)
            if score > best_score:
                best_score = score
                best_match = capability

        return best_match

    def _resolve_image_references(
        self,
        query: str,
        session_images: Dict[str, Dict[str, Any]],
        current_image_id: str = None,
        request_type: RequestType = RequestType.GENERAL_QUESTION
    ) -> List[str]:
        """
        Resolve temporal image references like "previous image", "last image", etc.

        Returns a list of target image IDs for the analysis.
        """
        image_ids = list(session_images.keys())
        if not image_ids:
            return []

        # If only one image, return it
        if len(image_ids) == 1:
            return image_ids

        # Determine temporal reference from query
        temporal_ref = self._detect_temporal_reference(query)

        # Sort images by acquisition date if available, otherwise by creation order
        sorted_images = self._sort_images_by_time(session_images)

        target_ids = []

        # For comparison requests, always ensure we have at least 2 images
        is_comparison = request_type == RequestType.IMAGE_COMPARISON
        
        # Check temporal reference FIRST, before falling back to current_image_id
        if temporal_ref == TemporalReference.CURRENT:
            # Use current/active image
            if current_image_id and current_image_id in session_images:
                target_ids.append(current_image_id)
            elif sorted_images:
                target_ids.append(sorted_images[-1][0])  # Most recent
        elif temporal_ref == TemporalReference.PREVIOUS:
            # Use the previous image (second most recent)
            if len(sorted_images) >= 2:
                target_ids.append(sorted_images[-2][0])
            elif sorted_images:
                target_ids.append(sorted_images[-1][0])
        elif temporal_ref == TemporalReference.LAST:
            # Use the most recent image
            if sorted_images:
                target_ids.append(sorted_images[-1][0])
        elif temporal_ref == TemporalReference.FIRST:
            # Use the first image
            if sorted_images:
                target_ids.append(sorted_images[0][0])
        elif temporal_ref == TemporalReference.ALL:
            # Use all images
            target_ids = [img_id for img_id, _, _ in sorted_images]
        else:
            # No explicit temporal reference
            if is_comparison and len(sorted_images) >= 2:
                # For comparison: use the two most recent images by default
                target_ids = [sorted_images[-1][0], sorted_images[-2][0]]
            elif current_image_id and current_image_id in session_images:
                # For non-comparison: use current_image_id if available
                target_ids.append(current_image_id)
            elif sorted_images:
                target_ids.append(sorted_images[-1][0])

        # For comparison requests, ensure we have at least 2 images
        if is_comparison and len(target_ids) < 2 and len(sorted_images) >= 2:
            # Use the two most recent images
            target_ids = [sorted_images[-1][0], sorted_images[-2][0]]

        return target_ids

    def _detect_temporal_reference(self, query: str) -> TemporalReference:
        """Detect temporal reference type from query."""
        for ref_type, keywords in self.temporal_keywords.items():
            if any(kw in query for kw in keywords):
                return ref_type
        return TemporalReference.CURRENT

    def _sort_images_by_time(self, session_images: Dict[str, Dict[str, Any]]) -> List[tuple]:
        """Sort images by acquisition date or creation time."""
        image_list = []
        for img_id, img_data in session_images.items():
            meta = img_data.get("metadata", {})
            # Try to get acquisition date
            acq_date = meta.get("acquisition_date")
            if not acq_date:
                # Fallback to some other timestamp or use order
                acq_date = meta.get("created_at", "")
            image_list.append((img_id, meta, acq_date))

        # Sort by acquisition date (most recent last)
        try:
            image_list.sort(key=lambda x: x[2] or "")
        except:
            pass  # Keep original order if sorting fails

        return image_list

    def _requires_scientific_computation(self, request_type: RequestType, query: str) -> bool:
        """Determine if scientific computation is needed."""
        if request_type in (RequestType.SCIENTIFIC_ANALYSIS, RequestType.IMAGE_COMPARISON):
            return True
        return False

    def _requires_historical_context(self, query: str) -> bool:
        """Determine if historical context from Graph Memory is needed."""
        return any(kw in query for kw in self.historical_keywords)

    def _requires_comparison(self, request_type: RequestType, query: str) -> bool:
        """Determine if comparison between images is needed."""
        if request_type == RequestType.IMAGE_COMPARISON:
            return True
        if any(kw in query for kw in self.comparison_keywords):
            return True
        return False

    def _requires_visualization(self, query: str) -> bool:
        """Determine if visualization is needed."""
        return any(kw in query for kw in self.visualization_keywords)

    def _requires_report(self, query: str) -> bool:
        """Determine if report generation is needed."""
        return any(kw in query for kw in self.report_keywords)

    def _extract_parameters(self, query: str, capability: Optional[AnalysisCapability]) -> Dict[str, Any]:
        """Extract analysis parameters from query."""
        params = {}

        # Check for MNDWI variant
        if capability == AnalysisCapability.NDWI and "mndwi" in query:
            params["use_mndwi"] = True

        # Check for soil adjustment factor for SAVI
        if capability == AnalysisCapability.SAVI:
            # Could parse L value from query like "SAVI with L=0.3"
            l_match = re.search(r'L\s*=\s*([0-9.]+)', query)
            if l_match:
                params["soil_adjustment_factor"] = float(l_match.group(1))

        return params

    def _calculate_confidence(self, request: StructuredAnalyticalRequest, query: str) -> float:
        """Calculate confidence score for the parsed request."""
        confidence = 0.5  # Base confidence

        # Boost for recognized capability
        if request.target_capability:
            confidence += 0.2

        # Boost for recognized request type
        if request.request_type != RequestType.GENERAL_QUESTION:
            confidence += 0.15

        # Boost for resolved image references
        if request.target_image_ids:
            confidence += 0.1

        # Boost for explicit comparison/historical/visualization
        if request.requires_comparison:
            confidence += 0.1
        if request.requires_historical_context:
            confidence += 0.05
        if request.requires_visualization:
            confidence += 0.05

        return min(confidence, 1.0)

    def _generate_parsed_intent(self, request: StructuredAnalyticalRequest) -> str:
        """Generate a human-readable summary of the parsed intent."""
        parts = []

        if request.target_capability:
            parts.append(f"{request.target_capability.value.upper()} analysis")

        if request.request_type == RequestType.IMAGE_COMPARISON:
            parts.append("comparison")
        elif request.request_type == RequestType.HISTORICAL_RETRIEVAL:
            parts.append("historical retrieval")
        elif request.request_type == RequestType.REPORT_GENERATION:
            parts.append("report generation")

        if request.target_image_ids:
            if len(request.target_image_ids) == 1:
                parts.append(f"on image {request.target_image_ids[0][:8]}")
            else:
                parts.append(f"on {len(request.target_image_ids)} images")

        return "; ".join(parts) if parts else "general query"

    def create_comparison_workflow(
        self,
        image_id_1: str,
        image_id_2: str,
        capability: AnalysisCapability,
        session_id: str = None
    ) -> AnalyticalWorkflow:
        """
        Create a specialized workflow for comparing two images.

        This is a convenience method for the common comparison use case.
        """
        from uuid import uuid4
        workflow = AnalyticalWorkflow(
            workflow_id=str(uuid4()),
            request_type=RequestType.IMAGE_COMPARISON
        )

        workflow.add_step(WorkflowStepType.VALIDATE_IMAGE, "Validate both images exist in session")
        workflow.add_step(WorkflowStepType.CHECK_SPECTRAL_BANDS,
                         f"Verify required spectral bands for {capability.value} on both images",
                         {"capability": capability.value, "image_ids": [image_id_1, image_id_2]})
        workflow.add_step(WorkflowStepType.CHECK_COMPATIBILITY,
                         "Check image compatibility for comparison",
                         {"image_id_1": image_id_1, "image_id_2": image_id_2})
        workflow.add_step(WorkflowStepType.RETRIEVE_HISTORY,
                         f"Retrieve existing {capability.value} results for both images",
                         {"target_image_ids": [image_id_1, image_id_2], "capability": capability.value})
        workflow.add_step(WorkflowStepType.EXECUTE_ANALYSIS,
                         f"Execute {capability.value} computation on both images",
                         {"capability": capability.value, "image_ids": [image_id_1, image_id_2]})
        workflow.add_step(WorkflowStepType.COMPARE_RESULTS,
                         f"Compare {capability.value} results between images",
                         {"target_image_ids": [image_id_1, image_id_2], "analysis_type": capability.value})
        workflow.add_step(WorkflowStepType.GENERATE_VISUALIZATION,
                         "Generate comparison visualization (difference map, side-by-side)")
        workflow.add_step(WorkflowStepType.GENERATE_EXPLANATION,
                         "Generate natural language explanation of comparison")

        return workflow


# Export the new classes
__all__ = [
    "RequestType",
    "AnalysisCapability",
    "WorkflowStepType",
    "WorkflowStatus",
    "WorkflowStep",
    "AnalyticalWorkflow",
    "StructuredAnalyticalRequest",
    "WorkflowExecutionResult",
    "TemporalReference",
    "ResolvedImageReference",
    "AnalysisPlanner",
]