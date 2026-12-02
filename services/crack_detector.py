
import cv2
import numpy as np
from PIL import Image


def analyze_surface_image(image_file):
    """
    Experimental surface-image processing.
    This is NOT a trained crack-detection AI model.
    Results must be verified by a qualified inspector.
    """

    image = Image.open(image_file).convert("RGB")
    rgb_image = np.array(image)

    # Convert RGB to grayscale for image processing
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    # Reduce minor image noise
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # Highlight strong edges and line-like features
    edges = cv2.Canny(denoised, 50, 150)

    # Create a red overlay to visualize detected edges
    output = rgb_image.copy()
    highlighted = edges > 0

    output[highlighted] = (
        255,
        55,
        85,
    )

    # Blend the highlighted edges with the original image
    blended = cv2.addWeighted(
        rgb_image,
        0.75,
        output,
        0.65,
        0,
    )

    # Calculate image-processing statistics only
    edge_percentage = float(np.mean(highlighted) * 100)

    return {
        "original_image": rgb_image,
        "edge_map": edges,
        "highlighted_image": blended,
        "edge_percentage": round(edge_percentage, 2),
        "image_size": image.size,
        "method": "Canny edge visualization",
        "warning": (
            "Experimental image processing only. "
            "Highlighted edges are not confirmed cracks."
        ),
    }
