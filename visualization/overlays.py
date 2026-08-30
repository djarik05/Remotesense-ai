import numpy as np
import cv2
from typing import Tuple, Optional, Dict, Any
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def create_overlay(base_image: np.ndarray, mask: np.ndarray, 
                   color: Tuple[int, int, int] = (255, 0, 0), 
                   alpha: float = 0.5) -> np.ndarray:
    """Create an overlay of mask on base image."""
    if base_image.dtype != np.uint8:
        base_image = np.clip(base_image, 0, 255).astype(np.uint8)
    
    if len(base_image.shape) == 2:
        base_image = cv2.cvtColor(base_image, cv2.COLOR_GRAY2RGB)
    elif base_image.shape[2] == 4:
        base_image = cv2.cvtColor(base_image, cv2.COLOR_RGBA2RGB)
    
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    
    mask_binary = (mask > 0).astype(np.uint8) * 255
    colored_mask = np.zeros_like(base_image)
    colored_mask[:] = color
    
    overlay = base_image.copy()
    for c in range(3):
        overlay[:, :, c] = np.where(
            mask_binary > 0,
            (1 - alpha) * base_image[:, :, c] + alpha * colored_mask[:, :, c],
            base_image[:, :, c]
        ).astype(np.uint8)
    
    return overlay


def create_side_by_side(left: np.ndarray, right: np.ndarray, 
                        labels: Tuple[str, str] = ("Original", "Analysis"),
                        gap: int = 10) -> np.ndarray:
    """Create side-by-side comparison image."""
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    
    max_h = max(h1, h2)
    
    if h1 != max_h:
        left = cv2.resize(left, (int(w1 * max_h / h1), max_h))
    if h2 != max_h:
        right = cv2.resize(right, (int(w2 * max_h / h2), max_h))
    
    if len(left.shape) == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2RGB)
    if len(right.shape) == 2:
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2RGB)
    if left.shape[2] == 4:
        left = cv2.cvtColor(left, cv2.COLOR_RGBA2RGB)
    if right.shape[2] == 4:
        right = cv2.cvtColor(right, cv2.COLOR_RGBA2RGB)
    
    gap_arr = np.ones((max_h, gap, 3), dtype=np.uint8) * 200
    combined = np.hstack([left, gap_arr, right])
    
    label_height = 40
    label_bar = np.ones((label_height, combined.shape[1], 3), dtype=np.uint8) * 240
    combined = np.vstack([label_bar, combined])
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, labels[0], (20, 28), font, 0.8, (50, 50, 50), 2)
    cv2.putText(combined, labels[1], (left.shape[1] + gap + 20, 28), font, 0.8, (50, 50, 50), 2)
    
    return combined


def create_mask_only(mask: np.ndarray, color_map: dict = None) -> np.ndarray:
    """Create visualization of mask only."""
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    
    if color_map is None:
        colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
        colored[mask > 0] = [255, 255, 255]
        colored[mask == 0] = [0, 0, 0]
    else:
        colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for value, color in color_map.items():
            colored[mask == value] = color
    
    return colored


def apply_colormap(data: np.ndarray, colormap: int = cv2.COLORMAP_VIRIDIS) -> np.ndarray:
    """Apply OpenCV colormap to single-channel data."""
    if data.dtype != np.uint8:
        data = normalize_for_display(data)
    
    colored = cv2.applyColorMap(data, colormap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def normalize_for_display(arr: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    """Normalize array for display using percentile clipping."""
    arr = arr.astype(np.float32)
    p2, p98 = np.percentile(arr, (p_low, p_high))
    arr = np.clip((arr - p2) / (p98 - p2 + 1e-8), 0, 1)
    return (arr * 255).astype(np.uint8)


def create_index_visualization(index_data: np.ndarray, 
                               vmin: float = -1, vmax: float = 1,
                               colormap: int = cv2.COLORMAP_VIRIDIS) -> np.ndarray:
    """Create visualization for spectral indices (NDVI, NDWI, etc.)."""
    normalized = np.clip((index_data - vmin) / (vmax - vmin + 1e-8), 0, 1)
    normalized = (normalized * 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, colormap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def create_classification_visualization(class_map: np.ndarray, 
                                        class_colors: dict = None) -> np.ndarray:
    """Create visualization for land cover classification."""
    if class_colors is None:
        class_colors = {
            0: (0, 0, 0),        # Undefined/Shadow
            1: (34, 139, 34),    # Vegetation - Forest Green
            2: (30, 144, 255),   # Water - Dodger Blue
            3: (178, 34, 34),    # Built-up - Firebrick
            4: (210, 180, 140),  # Bare Land - Tan
        }
    
    h, w = class_map.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in class_colors.items():
        vis[class_map == class_id] = color
    
    return vis


def blend_images(img1: np.ndarray, img2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend two images with alpha."""
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    return cv2.addWeighted(img1, 1 - alpha, img2, alpha, 0).astype(np.uint8)


def create_geospatial_overlay(base_image: np.ndarray, index_data: np.ndarray,
                               metadata: Dict[str, Any],
                               bounds: Optional[Tuple[float, float, float, float]] = None,
                               crs: Optional[str] = None) -> np.ndarray:
    """
    Create a geospatially-aware overlay with coordinate information.
    
    Args:
        base_image: Base RGB image
        index_data: Index data array (same spatial dimensions)
        metadata: Image metadata with geospatial info
        bounds: (minx, miny, maxx, maxy) geographic bounds
        crs: Coordinate reference system
        
    Returns:
        RGB overlay with coordinate grid/info
    """
    # Create the index visualization
    index_vis = create_index_visualization(index_data)
    
    # Blend with base image
    blended = blend_images(base_image, index_vis, alpha=0.6)
    
    # Add coordinate annotations if available
    if bounds and crs:
        h, w = blended.shape[:2]
        minx, miny, maxx, maxy = bounds
        
        # Add coordinate text
        font = cv2.FONT_HERSHEY_SIMPLEX
        coord_text = f"CRS: {crs}"
        cv2.putText(blended, coord_text, (10, h - 60), font, 0.6, (255, 255, 255), 2)
        cv2.putText(blended, coord_text, (10, h - 60), font, 0.6, (0, 0, 0), 1)
        
        bounds_text = f"Bounds: [{minx:.4f}, {miny:.4f}, {maxx:.4f}, {maxy:.4f}]"
        cv2.putText(blended, bounds_text, (10, h - 35), font, 0.5, (255, 255, 255), 2)
        cv2.putText(blended, bounds_text, (10, h - 35), font, 0.5, (0, 0, 0), 1)
        
        # Add corner coordinates
        corners = [
            (f"TL: {minx:.4f}, {maxy:.4f}", (10, 30)),
            (f"TR: {maxx:.4f}, {maxy:.4f}", (w - 200, 30)),
            (f"BL: {minx:.4f}, {miny:.4f}", (10, h - 10)),
            (f"BR: {maxx:.4f}, {miny:.4f}", (w - 200, h - 10)),
        ]
        for text, pos in corners:
            cv2.putText(blended, text, pos, font, 0.4, (255, 255, 255), 1)
    
    return blended


def create_comparison_visualization(image_1: np.ndarray, image_2: np.ndarray,
                                     index_1: np.ndarray, index_2: np.ndarray,
                                     diff_data: np.ndarray,
                                     labels: Tuple[str, str] = ("Image 1", "Image 2"),
                                     index_name: str = "Index") -> np.ndarray:
    """
    Create a 3-panel comparison visualization: Image 1, Image 2, Difference.
    
    Args:
        image_1, image_2: Base RGB images
        index_1, index_2: Index data for each image
        diff_data: Difference array (index_2 - index_1)
        labels: Labels for the two images
        index_name: Name of the index (NDVI, NDWI, etc.)
        
    Returns:
        Combined comparison visualization
    """
    # Create visualizations for each index
    vis_1 = create_index_visualization(index_1)
    vis_2 = create_index_visualization(index_2)
    
    # Create difference visualization (diverging colormap)
    diff_vis = create_index_visualization(diff_data, vmin=-1, vmax=1, 
                                           colormap=cv2.COLORMAP_RdBu if hasattr(cv2, 'COLORMAP_RdBu') else cv2.COLORMAP_JET)
    
    # Create side-by-side for base images
    base_combined = create_side_by_side(image_1, image_2, labels, gap=10)
    
    # Create side-by-side for index visualizations
    index_combined = create_side_by_side(vis_1, vis_2, 
                                          (f"{labels[0]} {index_name}", f"{labels[1]} {index_name}"), gap=10)
    
    # Add difference as third panel
    h_diff, w_diff = diff_vis.shape[:2]
    h_base = base_combined.shape[0]
    
    # Resize diff to match height
    if h_diff != h_base:
        diff_vis = cv2.resize(diff_vis, (int(w_diff * h_base / h_diff), h_base))
    
    gap_arr = np.ones((h_base, 10, 3), dtype=np.uint8) * 200
    combined = np.hstack([base_combined, gap_arr, index_combined, gap_arr, diff_vis])
    
    # Add header
    header_height = 50
    header = np.ones((header_height, combined.shape[1], 3), dtype=np.uint8) * 240
    combined = np.vstack([header, combined])
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, f"{index_name} Comparison: {labels[0]} vs {labels[1]}", (20, 35), font, 1.0, (50, 50, 50), 2)
    
    return combined