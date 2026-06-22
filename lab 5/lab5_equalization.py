import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def manual_histogram(image):
    hist = np.zeros(256, dtype=np.int64)
    rows, cols = image.shape
    for i in range(rows):
        for j in range(cols):
            intensity = image[i, j]
            hist[intensity] += 1
    return hist


def manual_equalization(image):
    hist = manual_histogram(image)
    total_pixels = image.shape[0] * image.shape[1]

    pdf = np.zeros(256, dtype=np.float64)
    for i in range(256):
        pdf[i] = hist[i] / total_pixels

    cdf = np.zeros(256, dtype=np.float64)
    running_sum = 0.0
    for i in range(256):
        running_sum += pdf[i]
        cdf[i] = running_sum

    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        mapped_value = int(round(255 * cdf[i]))
        if mapped_value < 0:
            mapped_value = 0
        if mapped_value > 255:
            mapped_value = 255
        mapping[i] = mapped_value

    equalized = np.zeros_like(image)
    rows, cols = image.shape
    for i in range(rows):
        for j in range(cols):
            equalized[i, j] = mapping[image[i, j]]

    return equalized, hist, manual_histogram(equalized)


def show_result(title, original, equalized, hist_original, hist_equalized):
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(original, cmap="gray")
    plt.title(f"Original {title}")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(equalized, cmap="gray")
    plt.title(f"Equalized {title}")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.bar(np.arange(256), hist_original, width=1.0)
    plt.title(f"Histogram Original {title}")
    plt.xlabel("Pixel Value")
    plt.ylabel("Count")
    plt.xlim(0, 255)

    plt.subplot(2, 2, 4)
    plt.bar(np.arange(256), hist_equalized, width=1.0)
    plt.title(f"Histogram Equalized {title}")
    plt.xlabel("Pixel Value")
    plt.ylabel("Count")
    plt.xlim(0, 255)

    plt.tight_layout()
    plt.show()


def process_image(path, title):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Could not load image at {path}")
        return

    equalized, hist_original, hist_equalized = manual_equalization(image)
    show_result(title, image, equalized, hist_original, hist_equalized)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    images = {
        "Bright": os.path.join(base_dir, "bright.jpg"),
        "Dark": os.path.join(base_dir, "dark.jpg"),
        "Low Contrast": os.path.join(base_dir, "lowcontrast.jpg"),
        "High Contrast": os.path.join(base_dir, "hightcontr.jpg")
    }

    for name, file_path in images.items():
        process_image(file_path, name)
