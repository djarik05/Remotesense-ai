from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Iterator
import json
import cv2

try:
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    rasterio = None
    RasterioIOError = Exception
    Window = None
except Exception as e:
    RASTERIO_AVAILABLE = False
    rasterio = None
    RasterioIOError = Exception
    Window = None


from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Iterator
import json
import cv2

try:
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    rasterio = None
    RasterioIOError = Exception
    Window = None
except Exception as e:
    RASTERIO_AVAILABLE = False
    rasterio = None
    RasterioIOError = Exception
    Window = None


class MetadataParser:
    def __init__(self, max_raster_size_mb: int = 500, max_dimension: int = 10000):
        self.supported_raster_formats = {'.tif', '.tiff'}
        self.supported_image_formats = {'.jpg', '.jpeg', '.png'}
        self._rasterio_available = RASTERIO_AVAILABLE
        self.max_raster_size_mb = max_raster_size_mb
        self.max_dimension = max_dimension
    
    def parse(self, file_path: str) -> Dict[str, Any]:
        """Parse metadata from image file."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix in self.supported_raster_formats:
            if not self._rasterio_available:
                raise ValueError("GeoTIFF support requires rasterio with GDAL. Please install GDAL system dependencies.")
            
            # Check raster size limits before parsing
            with rasterio.open(file_path) as src:
                estimated_mb = (src.width * src.height * src.count * 4) / (1024 * 1024)
                if estimated_mb > self.max_raster_size_mb:
                    raise ValueError(f"Raster too large: {estimated_mb:.1f}MB exceeds limit of {self.max_raster_size_mb}MB")
                if src.width > self.max_dimension or src.height > self.max_dimension:
                    raise ValueError(f"Raster dimensions ({src.width}x{src.height}) exceed limit of {self.max_dimension}px")
            
            return self._parse_geotiff(file_path)
        elif suffix in self.supported_image_formats:
            return self._parse_standard_image(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
    
    def _parse_geotiff(self, file_path: str) -> Dict[str, Any]:
        """Extract metadata from GeoTIFF file."""
        try:
            with rasterio.open(file_path) as src:
                crs_str = str(src.crs) if src.crs else None
                bounds_str = self._format_bounds(src.bounds) if src.bounds else None
                resolution_dict = self._get_resolution(src)
                acquisition_date = self._extract_acquisition_date(src)
                
                metadata = {
                    "file_name": Path(file_path).name,
                    "format": "GeoTIFF",
                    "width": src.width,
                    "height": src.height,
                    "band_count": src.count,
                    "bands": self._get_band_info(src),
                    "crs": crs_str,
                    "bounds": bounds_str,
                    "transform": list(src.transform) if src.transform else None,
                    "resolution": resolution_dict if resolution_dict.get("x") != 0 else None,
                    "dtype": str(src.dtypes[0]) if src.dtypes else "Unknown",
                    "nodata": src.nodata,
                    "acquisition_date": acquisition_date if acquisition_date != "Not available" else None,
                    "driver": src.driver,
                    "is_georeferenced": src.crs is not None,
                }
                
                if src.tags():
                    metadata["tags"] = dict(src.tags())
                
                return metadata
        except RasterioIOError as e:
            raise ValueError(f"Failed to read GeoTIFF: {str(e)}")
        except Exception as e:
            raise ValueError(f"Error parsing GeoTIFF metadata: {str(e)}")
    
    def _parse_standard_image(self, file_path: str) -> Dict[str, Any]:
        """Extract metadata from standard image formats (JPG, PNG)."""
        try:
            with Image.open(file_path) as img:
                metadata = {
                    "file_name": Path(file_path).name,
                    "format": img.format,
                    "width": img.width,
                    "height": img.height,
                    "band_count": len(img.getbands()),
                    "bands": list(img.getbands()),
                    "mode": img.mode,
                    "crs": None,
                    "bounds": None,
                    "resolution": None,
                    "dtype": "uint8",
                    "nodata": None,
                    "acquisition_date": None,
                    "driver": img.format,
                    "is_georeferenced": False,
                }
                
                if hasattr(img, 'tag') and img.tag:
                    metadata["tags"] = dict(img.tag)
                
                return metadata
        except Exception as e:
            raise ValueError(f"Error parsing image metadata: {str(e)}")
    
    def _get_band_info(self, src) -> List[Dict[str, Any]]:
        """Extract band information from rasterio dataset."""
        bands = []
        for i in range(1, src.count + 1):
            band_info = {
                "index": i,
                "name": f"Band {i}",
                "dtype": str(src.dtypes[i-1]) if i-1 < len(src.dtypes) else "Unknown",
            }
            
            # Use description as name if available
            if src.descriptions and i-1 < len(src.descriptions) and src.descriptions[i-1]:
                desc = src.descriptions[i-1]
                band_info["description"] = desc
                band_info["name"] = desc
            
            bands.append(band_info)
        return bands
    
    def _format_bounds(self, bounds) -> str:
        """Format rasterio bounds as readable string."""
        return f"[{bounds.left:.6f}, {bounds.bottom:.6f}, {bounds.right:.6f}, {bounds.top:.6f}]"
    
    def _get_resolution(self, src) -> Dict[str, Any]:
        """Extract resolution information."""
        if src.transform:
            return {
                "x": abs(src.transform.a),
                "y": abs(src.transform.e),
                "unit": "degrees" if src.crs and src.crs.is_geographic else "meters"
            }
        return {"x": None, "y": None, "unit": None}
    
    def _extract_acquisition_date(self, src) -> Optional[str]:
        """Try to extract acquisition date from metadata tags."""
        tags = src.tags()
        date_keys = ['ACQUISITION_DATE', 'DATE_ACQUIRED', 'acquisition_date', 'date', 'TIME']
        
        for key in date_keys:
            if key in tags:
                return tags[key]
        
        if 'TIFFTAG_DATETIME' in tags:
            return tags['TIFFTAG_DATETIME']
        
        return None
    
    def read_image_data(self, file_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read image data as numpy array along with metadata."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix in self.supported_raster_formats:
            if not self._rasterio_available:
                raise ValueError("GeoTIFF support requires rasterio with GDAL. Please install GDAL system dependencies.")
            return self._read_geotiff_data(file_path)
        elif suffix in self.supported_image_formats:
            return self._read_standard_image_data(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
    
    def _read_geotiff_data(self, file_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read GeoTIFF data as numpy array (first 3 bands for display)."""
        with rasterio.open(file_path) as src:
            data = src.read()
            metadata = self._parse_geotiff(file_path)
            
            if data.shape[0] == 1:
                data = data.squeeze(0)
            elif data.shape[0] >= 3:
                data = np.transpose(data[:3], (1, 2, 0))
            
            return data, metadata
    
    def read_all_bands(self, file_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read all bands from GeoTIFF for scientific analysis.
        
        Returns data in (H, W, C) format with all bands preserved.
        For large rasters, consider using read_bands_windowed() instead.
        """
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix not in self.supported_raster_formats:
            raise ValueError(f"read_all_bands only supports raster formats: {self.supported_raster_formats}")
        
        if not self._rasterio_available:
            raise ValueError("GeoTIFF support requires rasterio with GDAL.")
        
        # Check size limits
        with rasterio.open(file_path) as src:
            estimated_mb = (src.width * src.height * src.count * 4) / (1024 * 1024)
            if estimated_mb > self.max_raster_size_mb:
                raise ValueError(f"Raster too large: {estimated_mb:.1f}MB exceeds limit of {self.max_raster_size_mb}MB")
            if src.width > self.max_dimension or src.height > self.max_dimension:
                raise ValueError(f"Raster dimensions ({src.width}x{src.height}) exceed limit of {self.max_dimension}px")
        
        with rasterio.open(file_path) as src:
            data = src.read()  # Shape: (C, H, W)
            metadata = self._parse_geotiff(file_path)
            
            # Transpose to (H, W, C) format
            if data.shape[0] == 1:
                data = data.squeeze(0)
                data = data[:, :, np.newaxis]  # Make it (H, W, 1)
            else:
                data = np.transpose(data, (1, 2, 0))  # (H, W, C)
            
            return data, metadata
    
    def read_bands_windowed(self, file_path: str, window_size: int = 1024) -> Iterator[Tuple[np.ndarray, Window, Dict[str, Any]]]:
        """Read GeoTIFF bands in windows for memory-efficient processing of large rasters.
        
        Args:
            file_path: Path to the GeoTIFF file
            window_size: Size of each window (width and height in pixels)
            
        Yields:
            Tuple of (window_data, window, metadata) where window_data is (H, W, C)
        """
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix not in self.supported_raster_formats:
            raise ValueError(f"Windowed reading only supports raster formats: {self.supported_raster_formats}")
        
        if not self._rasterio_available:
            raise ValueError("GeoTIFF support requires rasterio with GDAL.")
        
        with rasterio.open(file_path) as src:
            metadata = self._parse_geotiff(file_path)
            height, width = src.height, src.width
            band_count = src.count
            
            # Calculate window grid
            for row_off in range(0, height, window_size):
                for col_off in range(0, width, window_size):
                    win_height = min(window_size, height - row_off)
                    win_width = min(window_size, width - col_off)
                    window = Window(col_off, row_off, win_width, win_height)
                    
                    # Read window data
                    data = src.read(window=window)  # Shape: (C, H, W)
                    
                    # Transpose to (H, W, C) format
                    if data.shape[0] == 1:
                        data = data.squeeze(0)
                        data = data[:, :, np.newaxis]  # Make it (H, W, 1)
                    else:
                        data = np.transpose(data, (1, 2, 0))  # (H, W, C)
                    
                    yield data, window, metadata
    
    def get_raster_info(self, file_path: str) -> Dict[str, Any]:
        """Get raster information without loading full data."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix not in self.supported_raster_formats:
            raise ValueError(f"Unsupported format: {suffix}")
        
        if not self._rasterio_available:
            raise ValueError("GeoTIFF support requires rasterio with GDAL.")
        
        with rasterio.open(file_path) as src:
            return {
                "width": src.width,
                "height": src.height,
                "band_count": src.count,
                "dtype": str(src.dtypes[0]) if src.dtypes else "Unknown",
                "crs": str(src.crs) if src.crs else None,
                "bounds": self._format_bounds(src.bounds) if src.bounds else None,
                "transform": list(src.transform) if src.transform else None,
                "nodata": src.nodata,
                "resolution": self._get_resolution(src),
                "estimated_memory_mb": (src.width * src.height * src.count * 4) / (1024 * 1024),  # float32 estimate
            }
    
    def _read_standard_image_data(self, file_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read standard image as numpy array."""
        with Image.open(file_path) as img:
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            elif img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            
            data = np.array(img)
            metadata = self._parse_standard_image(file_path)
            
            return data, metadata
    
    def get_rgb_preview(self, file_path: str, max_size: int = 1024) -> np.ndarray:
        """Get RGB preview of image for display."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix in self.supported_raster_formats:
            if not self._rasterio_available:
                # Fallback: use PIL for GeoTIFF if rasterio not available
                with Image.open(file_path) as img:
                    if img.mode == 'RGBA':
                        img = img.convert('RGB')
                    elif img.mode != 'RGB':
                        img = img.convert('RGB')
                    rgb = np.array(img)
            else:
                with rasterio.open(file_path) as src:
                    if src.count >= 3:
                        rgb = src.read([1, 2, 3])
                        rgb = np.transpose(rgb, (1, 2, 0))
                    elif src.count == 1:
                        band = src.read(1)
                        rgb = np.stack([band, band, band], axis=-1)
                    else:
                        band = src.read(1)
                        rgb = np.stack([band, band, band], axis=-1)
                    
                    rgb = self._normalize_for_display(rgb)
        else:
            with Image.open(file_path) as img:
                if img.mode == 'RGBA':
                    img = img.convert('RGB')
                elif img.mode != 'RGB':
                    img = img.convert('RGB')
                
                rgb = np.array(img)
        
        h, w = rgb.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            rgb = cv2.resize(rgb, (new_w, new_h))
        
        return rgb
    
    def _normalize_for_display(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array for display (0-255 uint8)."""
        arr = arr.astype(np.float32)
        p2, p98 = np.percentile(arr, (2, 98))
        arr = np.clip((arr - p2) / (p98 - p2 + 1e-8), 0, 1)
        return (arr * 255).astype(np.uint8)