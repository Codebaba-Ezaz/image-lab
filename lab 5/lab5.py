
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def manual_histogram(image):
    histogram = np.zeros(256, dtype=np.int64)
    rows, cols = image.shape
    for i in range(rows):
        for j in range(cols):
            pixel_value = image[i, j]
            histogram[pixel_value] += 1
    return histogram


def show_image_and_histogram(image, title):
    histogram = manual_histogram(image)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.bar(np.arange(256), histogram, width=1.0)
    plt.title(f"Histogram of {title}")
    plt.xlabel("Pixel Value")
    plt.ylabel("Count")
    plt.xlim(0, 255)
    plt.tight_layout()
    plt.show()

def process_image(image_path, title):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Could not load image at {image_path}")
        return

    show_image_and_histogram(image, title)

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_paths = {
        "Bright": os.path.join(base_dir, "bright.jpg"),
        "Dark": os.path.join(base_dir, "dark.jpg"),
        "Low Contrast": os.path.join(base_dir, "lowcontrast.jpg"),
        "High Contrast": os.path.join(base_dir, "hightcontr.jpg")
    }

    for title, path in image_paths.items():
        process_image(path, title)
