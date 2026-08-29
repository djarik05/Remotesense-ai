import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from typing import Dict, List, Tuple, Optional
import io
import base64


def create_histogram(data: np.ndarray, bins: int = 50, 
                     title: str = "Distribution", 
                     xlabel: str = "Value", 
                     ylabel: str = "Frequency",
                     color: str = "#2E86AB") -> str:
    """Create histogram and return as base64 encoded PNG."""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    flat_data = data.flatten()
    flat_data = flat_data[~np.isnan(flat_data)]
    
    if len(flat_data) == 0:
        plt.close(fig)
        return ""
    
    ax.hist(flat_data, bins=bins, color=color, alpha=0.7, edgecolor='white', linewidth=0.5)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    return _fig_to_base64(fig)


def create_pie_chart(labels: List[str], values: List[float],
                     title: str = "Area Distribution",
                     colors: List[str] = None) -> str:
    """Create pie chart and return as base64 encoded PNG."""
    if colors is None:
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    
    fig, ax = plt.subplots(figsize=(6, 4))
    
    wedges, texts, autotexts = ax.pie(values, labels=labels, autopct='%1.1f%%',
                                       colors=colors[:len(labels)], startangle=90,
                                       textprops={'fontsize': 9})
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    return _fig_to_base64(fig)


def create_bar_chart(categories: List[str], values: List[float],
                     title: str = "Metrics",
                     ylabel: str = "Value",
                     color: str = "#2E86AB") -> str:
    """Create bar chart and return as base64 encoded PNG."""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    bars = ax.bar(categories, values, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    return _fig_to_base64(fig)


def create_metric_cards(metrics: Dict[str, Dict[str, Any]]) -> str:
    """Create metric cards HTML for Streamlit."""
    html = '<div style="display: flex; gap: 12px; flex-wrap: wrap;">'
    
    for key, metric in metrics.items():
        value = metric.get("value", "N/A")
        unit = metric.get("unit", "")
        label = metric.get("label", key)
        delta = metric.get("delta", None)
        delta_color = metric.get("delta_color", "normal")
        
        card_html = f'''
        <div style="
            background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%);
            border-radius: 12px;
            padding: 16px 20px;
            min-width: 160px;
            flex: 1;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            border: 1px solid #e1e5e9;
        ">
            <div style="font-size: 12px; color: #666; font-weight: 500; margin-bottom: 4px;">
                {label}
            </div>
            <div style="font-size: 28px; font-weight: 700; color: #1a1a2e; line-height: 1.2;">
                {value}
                <span style="font-size: 14px; font-weight: 400; color: #888;">{unit}</span>
            </div>
        '''
        
        if delta is not None:
            delta_style = "color: #27ae60;" if delta_color == "normal" else "color: #e74c3c;"
            card_html += f'<div style="font-size: 11px; {delta_style} margin-top: 4px;">{delta}</div>'
        
        card_html += '</div>'
        html += card_html
    
    html += '</div>'
    return html


def _fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_str


def calculate_statistics(data: np.ndarray) -> Dict[str, float]:
    """Calculate basic statistics for array."""
    flat = data.flatten()
    flat = flat[~np.isnan(flat)]
    
    if len(flat) == 0:
        return {}
    
    return {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "median": float(np.median(flat)),
        "p25": float(np.percentile(flat, 25)),
        "p75": float(np.percentile(flat, 75)),
    }


def create_index_statistics(index_data: np.ndarray, index_name: str = "Index") -> Dict[str, Any]:
    """Create statistics for spectral index."""
    stats = calculate_statistics(index_data)
    
    if not stats:
        return {"error": "No valid data"}
    
    total_pixels = index_data.size
    valid_pixels = np.count_nonzero(~np.isnan(index_data))
    
    if index_name.upper() == "NDVI":
        veg_pixels = np.count_nonzero(index_data > 0.3)
        water_pixels = np.count_nonzero(index_data < 0)
        stats["vegetation_percentage"] = (veg_pixels / total_pixels) * 100
        stats["water_percentage"] = (water_pixels / total_pixels) * 100
        stats["bare_percentage"] = 100 - stats["vegetation_percentage"] - stats["water_percentage"]
    
    stats["valid_pixels"] = int(valid_pixels)
    stats["total_pixels"] = int(total_pixels)
    stats["coverage_percentage"] = (valid_pixels / total_pixels) * 100
    
    return stats