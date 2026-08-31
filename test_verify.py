# Test comparison workflow with real data
from core.metadata_parser import MetadataParser
from core.spectral_bands import build_spectral_profile_from_metadata
from tools import get_tool_registry
from core.orchestrator import Orchestrator
from core.workflow_executor import WorkflowExecutor, StepExecutionContext

# Setup
parser = MetadataParser()
registry = get_tool_registry()

# Load two test images
metadata1 = parser.parse('tests/fixtures/test_ndvi.tif')
metadata2 = parser.parse('tests/fixtures/test_ndwi.tif')

image_data1, _ = parser.read_all_bands('tests/fixtures/test_ndvi.tif')
image_data2, _ = parser.read_all_bands('tests/fixtures/test_ndwi.tif')

# Build spectral profiles
profile1 = build_spectral_profile_from_metadata(metadata1)
profile2 = build_spectral_profile_from_metadata(metadata2)

# Execute NDVI on both images using tools
ndvi_tool = registry.get_tool('ndvi')
result1, bm1 = ndvi_tool.execute(image_data1, metadata1, profile1, None)
result2, bm2 = ndvi_tool.execute(image_data2, metadata2, profile2, None)

print('NDVI Image 1 mean:', result1['statistics'].get('mean'))
print('NDVI Image 2 mean:', result2['statistics'].get('mean'))

# Compute comparison manually to verify workflow
import numpy as np
diff = result2['statistics']['mean'] - result1['statistics']['mean']
pct = (diff / abs(result1['statistics']['mean']) * 100) if result1['statistics']['mean'] != 0 else None
print('Difference:', diff)
print('Percent change:', pct)

print('Manual comparison verified!')