import os

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    image_path = os.path.join(base_dir, "image.jpg")
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is not None:
        return image, image_path

    image = np.zeros((256, 256), dtype=np.uint8)
    for i in range(256):
        for j in range(256):
            image[i, j] = (i + j) // 2
    cv2.circle(image, (90, 90), 40, 220, -1)
    cv2.rectangle(image, (150, 40), (220, 120), 100, -1)
    return image, "generated sample"


def contrast_stretch_method1(image):
    min_val = int(np.min(image))
    max_val = int(np.max(image))
    if max_val == min_val:
        return np.zeros_like(image)
    stretched = (image.astype(np.float32) - min_val) * 255.0 / (max_val - min_val)
    return np.clip(stretched, 0, 255).astype(np.uint8)


def contrast_stretch_method2(image, r1=70, r2=180, s1=0, s2=255):
    result = np.zeros_like(image, dtype=np.float32)
    image_float = image.astype(np.float32)

    first_region = image_float <= r1
    middle_region = (image_float > r1) & (image_float <= r2)
    last_region = image_float > r2

    if r1 != 0:
        result[first_region] = (s1 / r1) * image_float[first_region]
    else:
        result[first_region] = 0

    if r2 != r1:
        result[middle_region] = ((s2 - s1) / (r2 - r1)) * (image_float[middle_region] - r1) + s1
    else:
        result[middle_region] = image_float[middle_region]

    if image_float.max() != r2:
        result[last_region] = ((255 - s2) / max(255 - r2, 1)) * (image_float[last_region] - r2) + s2
    else:
        result[last_region] = 255

    return np.clip(result, 0, 255).astype(np.uint8)


def log_transformation(image):
    c = 255.0 / np.log(1 + np.max(image))
    transformed = c * np.log1p(image.astype(np.float32))
    return np.clip(transformed, 0, 255).astype(np.uint8)


def power_law_transformation(image, gamma=0.7):
    normalized = image.astype(np.float32) / 255.0
    transformed = 255.0 * np.power(normalized, gamma)
    return np.clip(transformed, 0, 255).astype(np.uint8)


def make_figure(original, results, output_path):
    items = [
        ("Original", original),
        ("Contrast Stretching 1", results["stretch1"]),
        ("Contrast Stretching 2", results["stretch2"]),
        ("Log Transformation", results["log"]),
        ("Power-law Transformation", results["power"]),
    ]

    plt.figure(figsize=(14, 8))
    for index, (title, image) in enumerate(items, start=1):
        plt.subplot(2, 3, index)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main():
    image, source_path = load_image()
    results = {
        "stretch1": contrast_stretch_method1(image),
        "stretch2": contrast_stretch_method2(image),
        "log": log_transformation(image),
        "power": power_law_transformation(image),
    }

    output_path = os.path.join(os.path.dirname(__file__), "lab7_results.png")
    make_figure(image, results, output_path)
    print(f"Loaded image from: {source_path}")
    print(f"Saved combined results to: {output_path}")


if __name__ == "__main__":
    main()
