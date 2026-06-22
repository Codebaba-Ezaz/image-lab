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


def get_window_values(image, row, col, size):
    half = size // 2
    values = []
    rows, cols = image.shape

    for i in range(row - half, row + half + 1):
        for j in range(col - half, col + half + 1):
            if 0 <= i < rows and 0 <= j < cols:
                values.append(int(image[i, j]))
            else:
                values.append(0)

    return values


def manual_min(values):
    minimum = values[0]
    for value in values[1:]:
        if value < minimum:
            minimum = value
    return minimum


def manual_max(values):
    maximum = values[0]
    for value in values[1:]:
        if value > maximum:
            maximum = value
    return maximum


def manual_mean(values):
    total = 0
    for value in values:
        total += value
    return total / len(values)


def manual_median(values):
    ordered = values[:]
    for index in range(1, len(ordered)):
        current = ordered[index]
        position = index - 1
        while position >= 0 and ordered[position] > current:
            ordered[position + 1] = ordered[position]
            position -= 1
        ordered[position + 1] = current

    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def lowpass_filter(image, size=3):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            values = get_window_values(image, row, col, size)
            result[row, col] = int(round(manual_mean(values)))

    return result


def median_filter(image, size=3):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            values = get_window_values(image, row, col, size)
            result[row, col] = int(round(manual_median(values)))

    return result


def max_filter(image, size=3):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            values = get_window_values(image, row, col, size)
            result[row, col] = manual_max(values)

    return result


def min_filter(image, size=3):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            values = get_window_values(image, row, col, size)
            result[row, col] = manual_min(values)

    return result


def midpoint_filter(image, size=3):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            values = get_window_values(image, row, col, size)
            result[row, col] = int(round((manual_min(values) + manual_max(values)) / 2.0))

    return result


def make_figure(original, results, output_path):
    items = [
        ("Original", original),
        ("Lowpass Filtering", results["lowpass"]),
        ("Median Filtering", results["median"]),
        ("Max Filtering", results["max"]),
        ("Min Filtering", results["min"]),
        ("Midpoint Filtering", results["midpoint"]),
    ]

    plt.figure(figsize=(14, 8))
    for index, (title, image) in enumerate(items, start=1):
        plt.subplot(2, 3, index)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main():
    image, source_path = load_image()

    results = {
        "lowpass": lowpass_filter(image),
        "median": median_filter(image),
        "max": max_filter(image),
        "min": min_filter(image),
        "midpoint": midpoint_filter(image),
    }

    output_path = os.path.join(os.path.dirname(__file__), "lab8_results.png")
    make_figure(image, results, output_path)
    print(f"Loaded image from: {source_path}")
    print(f"Saved combined results to: {output_path}")


if __name__ == "__main__":
    main()
