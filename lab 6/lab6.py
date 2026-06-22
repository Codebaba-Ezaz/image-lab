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
        image[i, :] = i
    cv2.circle(image, (80, 80), 40, 220, -1)
    cv2.rectangle(image, (150, 40), (220, 110), 120, -1)
    cv2.line(image, (20, 220), (230, 140), 255, 4)
    return image, "generated sample"


def create_second_image(image):
    shifted = np.roll(image, 25, axis=1)
    adjusted = cv2.convertScaleAbs(shifted, alpha=1.0, beta=25)
    return adjusted


def add_images(image1, image2):
    return cv2.add(image1, image2)


def subtract_images(image1, image2):
    return cv2.subtract(image1, image2)


def multiply_images(image1, image2):
    result = (image1.astype(np.float32) * image2.astype(np.float32)) / 255.0
    return np.clip(result, 0, 255).astype(np.uint8)


def average_images(image1, image2):
    result = (image1.astype(np.float32) + image2.astype(np.float32)) / 2.0
    return np.clip(result, 0, 255).astype(np.uint8)


def bitwise_operations(image1, image2):
    return cv2.bitwise_and(image1, image2), cv2.bitwise_or(image1, image2), cv2.bitwise_xor(image1, image2)


def crop_image(image):
    rows, cols = image.shape
    start_row = rows // 4
    end_row = start_row + rows // 2
    start_col = cols // 4
    end_col = start_col + cols // 2
    return image[start_row:end_row, start_col:end_col]


def rotate_image(image, angle=30):
    rows, cols = image.shape
    matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (cols, rows))


def flip_image(image):
    return cv2.flip(image, 1)


def zoom_image(image, scale=1.5):
    rows, cols = image.shape
    zoomed = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    return zoomed[:rows, :cols] if scale >= 1 else zoomed


def shrink_image(image, scale=0.5):
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def pad_to_same_size(image, target_shape):
    target_rows, target_cols = target_shape
    rows, cols = image.shape
    padded = np.zeros((target_rows, target_cols), dtype=np.uint8)
    copy_rows = min(rows, target_rows)
    copy_cols = min(cols, target_cols)
    padded[:copy_rows, :copy_cols] = image[:copy_rows, :copy_cols]
    return padded


def make_demo_figure(original, second, results, output_path):
    items = [
        ("Original", original),
        ("Second Image", second),
        ("Addition", results["addition"]),
        ("Subtraction", results["subtraction"]),
        ("Multiplication", results["multiplication"]),
        ("Averaging", results["average"]),
        ("AND", results["and"]),
        ("OR", results["or"]),
        ("XOR", results["xor"]),
        ("Crop", results["crop"]),
        ("Rotate", results["rotate"]),
        ("Flip", results["flip"]),
        ("Zoom", results["zoom"]),
        ("Shrink", results["shrink"]),
    ]

    plt.figure(figsize=(16, 12))
    for index, (title, image) in enumerate(items, start=1):
        plt.subplot(4, 4, index)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")

    for index in range(len(items) + 1, 17):
        plt.subplot(4, 4, index)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main():
    original, source_path = load_image()
    second = create_second_image(original)

    second_same_size = pad_to_same_size(second, original.shape)
    shrinked = shrink_image(original)
    shrinked_same_size = pad_to_same_size(shrinked, original.shape)

    bitwise_and_img, bitwise_or_img, bitwise_xor_img = bitwise_operations(original, second_same_size)

    results = {
        "addition": add_images(original, second_same_size),
        "subtraction": subtract_images(original, second_same_size),
        "multiplication": multiply_images(original, second_same_size),
        "average": average_images(original, second_same_size),
        "and": bitwise_and_img,
        "or": bitwise_or_img,
        "xor": bitwise_xor_img,
        "crop": pad_to_same_size(crop_image(original), original.shape),
        "rotate": rotate_image(original),
        "flip": flip_image(original),
        "zoom": pad_to_same_size(zoom_image(original), original.shape),
        "shrink": shrinked_same_size,
    }

    output_path = os.path.join(os.path.dirname(__file__), "lab6_results.png")
    make_demo_figure(original, second_same_size, results, output_path)
    print(f"Loaded image from: {source_path}")
    print(f"Saved combined results to: {output_path}")


if __name__ == "__main__":
    main()
