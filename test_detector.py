
import numpy as np
from PIL import Image
from services.crack_detector import analyze_surface_image

# Create a simple artificial test image
test_image = np.full((200, 300, 3), 180, dtype=np.uint8)

# Draw dark lines for testing the image-processing pipeline
test_image[95:98, 30:250] = 30
test_image[60:150, 140:143] = 40

image = Image.fromarray(test_image)
image.save("data/images/test_surface.png")

with open("data/images/test_surface.png", "rb") as file:
    result = analyze_surface_image(file)

print("Image processing test completed!")
print("Image size:", result["image_size"])
print("Edge percentage:", result["edge_percentage"])
print("Method:", result["method"])
print("Note:", result["warning"])
