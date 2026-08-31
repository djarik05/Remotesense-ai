"""Tests for Phase 6 Analysis Planner."""
import pytest
from core.nl_intent import (
    AnalysisPlanner, StructuredAnalyticalRequest, RequestType, 
    AnalysisCapability, TemporalReference, WorkflowStepType
)
from core.orchestrator import Orchestrator


class TestAnalysisPlanner:
    """Tests for the AnalysisPlanner class."""
    
    def setup_method(self):
        self.orchestrator = Orchestrator()
        self.planner = AnalysisPlanner(orchestrator=self.orchestrator)
        
        # Sample session images with metadata
        self.session_images = {
            "img_1": {
                "metadata": {
                    "file_name": "image_1.tif",
                    "acquisition_date": "2024-01-15",
                    "width": 512,
                    "height": 512,
                    "band_count": 4,
                }
            },
            "img_2": {
                "metadata": {
                    "file_name": "image_2.tif",
                    "acquisition_date": "2024-02-15",
                    "width": 512,
                    "height": 512,
                    "band_count": 4,
                }
            },
            "img_3": {
                "metadata": {
                    "file_name": "image_3.tif",
                    "acquisition_date": "2024-03-15",
                    "width": 512,
                    "height": 512,
                    "band_count": 4,
                }
            },
        }
    
    def test_planner_initialization(self):
        """Test that planner initializes correctly."""
        assert self.planner.orchestrator == self.orchestrator
        assert self.planner.session_service is None
    
    def test_classify_scientific_analysis_request(self):
        """Test classification of scientific analysis requests."""
        query = "Calculate NDVI for this image"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.SCIENTIFIC_ANALYSIS
        assert request.target_capability == AnalysisCapability.NDVI
        assert request.requires_scientific_computation is True
    
    def test_classify_ndwi_request(self):
        """Test classification of NDWI requests."""
        query = "Show me water bodies using NDWI"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.SCIENTIFIC_ANALYSIS
        assert request.target_capability == AnalysisCapability.NDWI
    
    def test_classify_comparison_request(self):
        """Test classification of comparison requests."""
        query = "Compare vegetation between the two images"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.IMAGE_COMPARISON
        assert request.target_capability == AnalysisCapability.NDVI
        assert request.requires_comparison is True
        assert len(request.target_image_ids) >= 2
    
    def test_classify_historical_retrieval(self):
        """Test classification of historical retrieval requests."""
        query = "What was the NDVI from my previous analysis?"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.HISTORICAL_RETRIEVAL
        assert request.target_capability == AnalysisCapability.NDVI
        assert request.requires_historical_context is True
    
    def test_classify_visualization_request(self):
        """Test classification of visualization requests."""
        query = "Visualize the NDVI result"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.VISUALIZATION_REQUEST
        assert request.requires_visualization is True
    
    def test_classify_report_generation(self):
        """Test classification of report generation requests."""
        query = "Generate a report for the NDVI analysis"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.REPORT_GENERATION
        assert request.requires_report is True
    
    def test_classify_image_management(self):
        """Test classification of image management requests."""
        query = "Switch to the previous image"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.IMAGE_MANAGEMENT
    
    def test_classify_metadata_inspection(self):
        """Test classification of metadata inspection requests."""
        query = "What is the resolution of this image?"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.METADATA_INSPECTION
    
    def test_classify_general_question(self):
        """Test classification of general questions."""
        query = "What does this satellite image show?"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.request_type == RequestType.GENERAL_QUESTION
    
    def test_resolve_current_image_reference(self):
        """Test resolving 'current' image reference."""
        query = "Analyze the current image"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert "img_1" in request.target_image_ids
    
    def test_resolve_previous_image_reference(self):
        """Test resolving 'previous' image reference."""
        query = "Compare with the previous image"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_3"  # Most recent
        )
        
        # Should resolve to img_2 (second most recent by date)
        assert "img_2" in request.target_image_ids
    
    def test_resolve_last_image_reference(self):
        """Test resolving 'last' image reference."""
        query = "Show me the last image"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        # Should resolve to most recent (img_3)
        assert "img_3" in request.target_image_ids
    
    def test_resolve_first_image_reference(self):
        """Test resolving 'first' image reference."""
        query = "Analyze the first image"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_3"
        )
        
        # Should resolve to earliest (img_1)
        assert "img_1" in request.target_image_ids
    
    def test_resolve_all_images_for_comparison(self):
        """Test that comparison requests use all available images."""
        query = "Compare all images"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert len(request.target_image_ids) == 3
    
    def test_extract_parameters_mndwi(self):
        """Test parameter extraction for MNDWI."""
        query = "Calculate MNDWI for water detection"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.parameters.get("use_mndwi") is True
    
    def test_confidence_calculation(self):
        """Test confidence scoring."""
        # High confidence: specific capability + comparison + images
        query = "Compare NDVI between the two images"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.confidence > 0.7
        
        # Lower confidence: vague query
        query = "Analyze this"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert request.confidence < 0.8
    
    def test_parsed_intent_generation(self):
        """Test generation of human-readable parsed intent."""
        query = "Compare NDVI between the two images"
        request = self.planner.parse_natural_language_request(
            query=query,
            session_images=self.session_images,
            current_image_id="img_1"
        )
        
        assert "NDVI" in request.parsed_intent
        assert "comparison" in request.parsed_intent.lower()
    
    def test_create_comparison_workflow(self):
        """Test creating a comparison workflow."""
        workflow = self.planner.create_comparison_workflow(
            image_id_1="img_1",
            image_id_2="img_2",
            capability=AnalysisCapability.NDVI,
            session_id="test_session"
        )
        
        assert workflow.request_type == RequestType.IMAGE_COMPARISON
        assert len(workflow.steps) >= 7  # Multiple steps for comparison
        
        # Check step types
        step_types = [s.step_type for s in workflow.steps]
        assert WorkflowStepType.VALIDATE_IMAGE in step_types
        assert WorkflowStepType.CHECK_SPECTRAL_BANDS in step_types
        assert WorkflowStepType.CHECK_COMPATIBILITY in step_types
        assert WorkflowStepType.RETRIEVE_HISTORY in step_types
        assert WorkflowStepType.EXECUTE_ANALYSIS in step_types
        assert WorkflowStepType.COMPARE_RESULTS in step_types
        assert WorkflowStepType.GENERATE_VISUALIZATION in step_types
        assert WorkflowStepType.GENERATE_EXPLANATION in step_types


class TestOrchestratorPlannerIntegration:
    """Tests for Orchestrator integration with AnalysisPlanner."""
    
    def setup_method(self):
        self.orchestrator = Orchestrator()
        
        self.session_images = {
            "img_1": {
                "metadata": {
                    "file_name": "image_1.tif",
                    "acquisition_date": "2024-01-15",
                    "width": 512,
                    "height": 512,
                    "band_count": 4,
                }
            },
            "img_2": {
                "metadata": {
                    "file_name": "image_2.tif",
                    "acquisition_date": "2024-02-15",
                    "width": 512,
                    "height": 512,
                    "band_count": 4,
                }
            },
        }
        self.orchestrator.session_images = self.session_images
        self.orchestrator.context.current_image_id = "img_1"
    
    def test_parse_analytical_request_method(self):
        """Test the orchestrator's parse_analytical_request method."""
        query = "Compare vegetation health between images"
        request = self.orchestrator.parse_analytical_request(
            query=query,
            session_id="test_session",
            user_id="test_user"
        )
        
        assert isinstance(request, StructuredAnalyticalRequest)
        assert request.request_type == RequestType.IMAGE_COMPARISON
        assert request.target_capability == AnalysisCapability.NDVI
    
    def test_create_workflow_from_request(self):
        """Test creating workflow from parsed request."""
        request = self.orchestrator.parse_analytical_request(
            query="Calculate NDVI",
            session_id="test_session",
            user_id="test_user"
        )
        
        workflow = self.orchestrator.create_workflow_from_request(request)
        
        assert workflow.request_type == RequestType.SCIENTIFIC_ANALYSIS
        assert len(workflow.steps) >= 4
    
    def test_create_comparison_workflow_method(self):
        """Test the orchestrator's create_comparison_workflow method."""
        workflow = self.orchestrator.create_comparison_workflow(
            image_id_1="img_1",
            image_id_2="img_2",
            capability=AnalysisCapability.NDVI,
            session_id="test_session"
        )
        
        assert workflow.request_type == RequestType.IMAGE_COMPARISON
        assert len(workflow.steps) >= 7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])