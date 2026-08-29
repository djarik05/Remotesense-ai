"""Create test GeoTIFF files for NDVI/NDWI testing."""
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from pathlib import Path


def create_test_ndvi_geotiff(output_path: str = "tests/fixtures/test_ndvi.tif"):
    """Create a test GeoTIFF with Red and NIR bands for NDVI testing.
    
    Creates a 100x100 pixel image with:
    - Band 1: Red (simulated vegetation: low values, soil: high values)
    - Band 2: Green
    - Band 3: Blue  
    - Band 4: NIR (simulated vegetation: high values, soil: low values)
    
    This creates a pattern where NDVI should be:
    - High (>0.5) in vegetation areas
    - Low (<0) in water areas
    - Medium (0.2-0.3) in bare soil
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    height, width = 100, 100
    
    # Create synthetic bands
    # Red band: vegetation absorbs red (low), soil reflects (high)
    red = np.ones((height, width), dtype=np.float32) * 0.3  # Base soil reflectance
    red[20:40, 20:40] = 0.05   # Dense vegetation patch (low red)
    red[60:80, 60:80] = 0.25   # Sparse vegetation
    red[10:15, 10:15] = 0.02   # Water (very low red)
    
    # NIR band: vegetation reflects strongly (high), soil/water low
    nir = np.ones((height, width), dtype=np.float32) * 0.2  # Base soil reflectance
    nir[20:40, 20:40] = 0.7    # Dense vegetation (high NIR)
    nir[60:80, 60:80] = 0.35   # Sparse vegetation
    nir[10:15, 10:15] = 0.01   # Water (very low NIR)
    
    # Green and Blue bands (for RGB preview)
    green = np.ones((height, width), dtype=np.float32) * 0.25
    green[20:40, 20:40] = 0.15
    green[60:80, 60:80] = 0.22
    
    blue = np.ones((height, width), dtype=np.float32) * 0.2
    blue[20:40, 20:40] = 0.1
    blue[60:80, 60:80] = 0.18
    
    # Stack bands: Red, Green, Blue, NIR
    data = np.stack([red, green, blue, nir], axis=0)
    
    # Create transform (10m resolution, UTM zone 33N)
    transform = from_bounds(500000, 4500000, 501000, 4501000, width, height)
    crs = "EPSG:32633"
    
    # Write GeoTIFF
    tags = {
        "SENSOR": "TEST",
        "SPACECRAFT_NAME": "TestSat",
        "ACQUISITION_DATE": "2024-01-15",
    }
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=4,
        dtype=rasterio.float32,
        crs=crs,
        transform=transform,
        compress='lzw',
    ) as dst:
        dst.write(data.astype(np.float32))
        dst.descriptions = ["Red", "Green", "Blue", "NIR"]
        dst.update_tags(**tags)
    
    print(f"Created test GeoTIFF: {output_path}")
    
    # Verify NDVI calculation
    ndvi = (nir - red) / (nir + red + 1e-8)
    print(f"NDVI stats:")
    print(f"  Mean: {np.mean(ndvi):.4f}")
    print(f"  Min: {np.min(ndvi):.4f}")
    print(f"  Max: {np.max(ndvi):.4f}")
    print(f"  Vegetation patch (20:40, 20:40) mean NDVI: {np.mean(ndvi[20:40, 20:40]):.4f}")
    print(f"  Water patch (10:15, 10:15) mean NDVI: {np.mean(ndvi[10:15, 10:15]):.4f}")
    print(f"  Sparse veg patch (60:80, 60:80) mean NDVI: {np.mean(ndvi[60:80, 60:80]):.4f}")
    print(f"  Soil background mean NDVI: {np.mean(ndvi[50:55, 50:55]):.4f}")


def create_test_ndwi_geotiff(output_path: str = "tests/fixtures/test_ndwi.tif"):
    """Create a test GeoTIFF with Green, NIR, SWIR bands for NDWI/MNDWI testing."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    height, width = 100, 100
    
    # Green band
    green = np.ones((height, width), dtype=np.float32) * 0.25
    green[20:40, 20:40] = 0.15    # Vegetation
    green[10:15, 10:15] = 0.05    # Water
    green[60:80, 60:80] = 0.22    # Sparse vegetation
    
    # NIR band
    nir = np.ones((height, width), dtype=np.float32) * 0.2
    nir[20:40, 20:40] = 0.7       # Vegetation
    nir[10:15, 10:15] = 0.01      # Water (very low)
    nir[60:80, 60:80] = 0.35      # Sparse vegetation
    
    # SWIR band
    swir = np.ones((height, width), dtype=np.float32) * 0.3
    swir[20:40, 20:40] = 0.15     # Vegetation (lower SWIR)
    swir[10:15, 10:15] = 0.02     # Water (very low)
    swir[60:80, 60:80] = 0.25     # Sparse vegetation
    
    # Red and Blue for RGB
    red = np.ones((height, width), dtype=np.float32) * 0.3
    red[20:40, 20:40] = 0.05
    red[10:15, 10:15] = 0.02
    
    blue = np.ones((height, width), dtype=np.float32) * 0.2
    blue[20:40, 20:40] = 0.1
    blue[10:15, 10:15] = 0.02
    
    # Stack bands: Red, Green, Blue, NIR, SWIR
    data = np.stack([red, green, blue, nir, swir], axis=0)
    
    transform = from_bounds(500000, 4500000, 501000, 4501000, width, height)
    crs = "EPSG:32633"
    
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=5,
        dtype=rasterio.float32,
        crs=crs,
        transform=transform,
        compress='lzw',
    ) as dst:
        dst.write(data.astype(np.float32))
        dst.descriptions = ["Red", "Green", "Blue", "NIR", "SWIR1"]
        dst.update_tags(**{
            "SENSOR": "TEST",
            "SPACECRAFT_NAME": "TestSat",
        })
    
    print(f"Created test GeoTIFF: {output_path}")
    
    # Verify NDWI calculation
    ndwi = (green - nir) / (green + nir + 1e-8)
    mndwi = (green - swir) / (green + swir + 1e-8)
    
    print(f"NDWI stats:")
    print(f"  Water patch (10:15, 10:15) mean NDWI: {np.mean(ndwi[10:15, 10:15]):.4f}")
    print(f"  Vegetation patch (20:40, 20:40) mean NDWI: {np.mean(ndwi[20:40, 20:40]):.4f}")
    print(f"MNDWI stats:")
    print(f"  Water patch (10:15, 10:15) mean MNDWI: {np.mean(mndwi[10:15, 10:15]):.4f}")
    print(f"  Vegetation patch (20:40, 20:40) mean MNDWI: {np.mean(mndwi[20:40, 20:40]):.4f}")


def create_rgb_only_geotiff(output_path: str = "tests/fixtures/test_rgb.tif"):
    """Create a test GeoTIFF with only RGB bands (no NIR)."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    height, width = 100, 100
    
    red = np.ones((height, width), dtype=np.float32) * 0.3
    green = np.ones((height, width), dtype=np.float32) * 0.25
    blue = np.ones((height, width), dtype=np.float32) * 0.2
    
    # Add some variation
    red[20:40, 20:40] = 0.1
    green[20:40, 20:40] = 0.3
    blue[20:40, 20:40] = 0.15
    
    data = np.stack([red, green, blue], axis=0)
    
    transform = from_bounds(500000, 4500000, 501000, 4501000, width, height)
    crs = "EPSG:32633"
    
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=3,
        dtype=rasterio.float32,
        crs=crs,
        transform=transform,
        compress='lzw',
    ) as dst:
        dst.write(data.astype(np.float32))
        dst.descriptions = ["Red", "Green", "Blue"]
    
    print(f"Created RGB-only GeoTIFF: {output_path}")


if __name__ == "__main__":
    create_test_ndvi_geotiff()
    print()
    create_test_ndwi_geotiff()
    print()
    create_rgb_only_geotiff()