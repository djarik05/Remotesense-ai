"""Natural Language Intent Understanding for Phase 5.
Structured request/response models for analytical workflow orchestration."""
from typing import Dict, Any, List, Optional, Literal, Union
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.orchestrator import Orchestrator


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
            workflow.add_step(WorkflowStepType.CHECK_COMPATIBILITY,
                             "Check image compatibility for comparison")
            workflow.add_step(WorkflowStepType.RETRIEVE_HISTORY,
                             "Retrieve existing analysis results for both images",
                             {"target_image_ids": self.target_image_ids})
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

class WorkflowExecutionResult:
    """Result of a workflow execution."""
    workflow_id: str
    success: bool
    final_result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    step_results: List[Dict[str, Any]] = field(default_factory=list)
    execution_time_ms: int = 0
    scientific_results: List[Dict[str, Any]] = field(default_factory=list)





