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


def get_window_value(image, row, col):
    rows, cols = image.shape
    if 0 <= row < rows and 0 <= col < cols:
        return int(image[row, col])
    return 0


def apply_kernel(image, kernel):
    rows, cols = image.shape
    kernel_rows = len(kernel)
    kernel_cols = len(kernel[0])
    row_offset = kernel_rows // 2
    col_offset = kernel_cols // 2
    result = np.zeros((rows, cols), dtype=np.float32)

    for row in range(rows):
        for col in range(cols):
            total = 0.0
            for i in range(kernel_rows):
                for j in range(kernel_cols):
                    source_row = row + i - row_offset
                    source_col = col + j - col_offset
                    total += get_window_value(image, source_row, source_col) * kernel[i][j]
            result[row, col] = total

    return result


def manual_max_2d(values):
    maximum = values[0][0]
    for row in values:
        for value in row:
            if value > maximum:
                maximum = value
    return maximum


def manual_min_2d(values):
    minimum = values[0][0]
    for row in values:
        for value in row:
            if value < minimum:
                minimum = value
    return minimum


def scale_to_uint8(image):
    rows, cols = image.shape
    minimum = float(image[0, 0])
    maximum = float(image[0, 0])

    for row in range(rows):
        for col in range(cols):
            value = float(image[row, col])
            if value < minimum:
                minimum = value
            if value > maximum:
                maximum = value

    if maximum == minimum:
        return np.zeros((rows, cols), dtype=np.uint8)

    result = np.zeros((rows, cols), dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            normalized = (float(image[row, col]) - minimum) * 255.0 / (maximum - minimum)
            if normalized < 0:
                normalized = 0
            if normalized > 255:
                normalized = 255
            result[row, col] = int(round(normalized))

    return result


def high_pass_filter(image):
    kernel = [
        [-1, -1, -1],
        [-1, 8, -1],
        [-1, -1, -1],
    ]
    filtered = apply_kernel(image, kernel)
    result = image.astype(np.float32) + filtered
    return np.clip(result, 0, 255).astype(np.uint8)


def lowpass_filter(image, size=3):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)
    area = size * size
    half = size // 2

    for row in range(rows):
        for col in range(cols):
            total = 0
            for i in range(-half, half + 1):
                for j in range(-half, half + 1):
                    total += get_window_value(image, row + i, col + j)
            result[row, col] = int(round(total / area))

    return result


def high_boost_filter(image, boost_factor=1.5):
    blurred = lowpass_filter(image)
    mask = image.astype(np.float32) - blurred.astype(np.float32)
    result = image.astype(np.float32) + boost_factor * mask
    return np.clip(result, 0, 255).astype(np.uint8)


def derivative_magnitude(image, gx_kernel, gy_kernel):
    gx = apply_kernel(image, gx_kernel)
    gy = apply_kernel(image, gy_kernel)
    magnitude = np.zeros_like(gx)

    rows, cols = gx.shape
    for row in range(rows):
        for col in range(cols):
            value = abs(gx[row, col]) + abs(gy[row, col])
            if value > 255:
                value = 255
            magnitude[row, col] = value

    return scale_to_uint8(magnitude)


def prewitt_filter(image):
    gx_kernel = [
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1],
    ]
    gy_kernel = [
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1],
    ]
    return derivative_magnitude(image, gx_kernel, gy_kernel)


def sobel_filter(image):
    gx_kernel = [
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ]
    gy_kernel = [
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1],
    ]
    return derivative_magnitude(image, gx_kernel, gy_kernel)


def robert_filter(image):
    rows, cols = image.shape
    result = np.zeros((rows, cols), dtype=np.uint8)

    for row in range(rows):
        for col in range(cols):
            p1 = get_window_value(image, row, col)
            p2 = get_window_value(image, row + 1, col + 1)
            p3 = get_window_value(image, row, col + 1)
            p4 = get_window_value(image, row + 1, col)
            gx = p1 - p2
            gy = p3 - p4
            value = abs(gx) + abs(gy)
            if value > 255:
                value = 255
            result[row, col] = value

    return result


def laplacian_filter(image):
    kernel = [
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0],
    ]
    filtered = apply_kernel(image, kernel)
    result = image.astype(np.float32) + filtered
    return np.clip(result, 0, 255).astype(np.uint8)


def make_figure(original, results, output_path):
    items = [
        ("Original", original),
        ("High Pass", results["high_pass"]),
        ("High Boost", results["high_boost"]),
        ("Prewitt", results["prewitt"]),
        ("Sobel", results["sobel"]),
        ("Robert", results["robert"]),
        ("Laplacian", results["laplacian"]),
    ]

    plt.figure(figsize=(16, 10))
    for index, (title, image) in enumerate(items, start=1):
        plt.subplot(2, 4, index)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")

    plt.subplot(2, 4, 8)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main():
    image, source_path = load_image()

    results = {
        "high_pass": high_pass_filter(image),
        "high_boost": high_boost_filter(image),
        "prewitt": prewitt_filter(image),
        "sobel": sobel_filter(image),
        "robert": robert_filter(image),
        "laplacian": laplacian_filter(image),
    }

    output_path = os.path.join(os.path.dirname(__file__), "lab9_results.png")
    make_figure(image, results, output_path)
    print(f"Loaded image from: {source_path}")
    print(f"Saved combined results to: {output_path}")


if __name__ == "__main__":
    main()
