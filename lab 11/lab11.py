import os

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ---------------- Image loading ----------------
def load_image():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "image.jpg"),
        os.path.join(os.path.dirname(here), "image.jpg"),
    ]
    for p in candidates:
        image = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            image = cv2.resize(image, (400, 400))
            _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            return binary.astype(np.uint8), p

    # Synthetic sample: a square with a hole punched in it, so region-filling
    # and boundary/skeleton operations all have something meaningful to show.
    image = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(image, (60, 60), (240, 240), 255, -1)
    cv2.rectangle(image, (110, 110), (190, 190), 0, -1)
    cv2.circle(image, (150, 150), 15, 255, -1)
    return image, "generated sample"


def to_bool(binary_img):
    return binary_img.astype(bool)


def to_uint8(bool_img):
    return (bool_img.astype(np.uint8)) * 255


# ---------------- Basic morphology ----------------
def dilation(image, size=3):
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.dilate(image, kernel, iterations=1)


def erosion(image, size=3):
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.erode(image, kernel, iterations=1)


def opening(image, size=3):
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


def closing(image, size=3):
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


def boundary_detection(image, size=3):
    kernel = np.ones((size, size), dtype=np.uint8)
    eroded = cv2.erode(image, kernel, iterations=1)
    return cv2.subtract(image, eroded)  # safe against uint8 underflow


# ---------------- Region filling ----------------
def region_fill(image):
    """Classic 'imfill' hole filling: flood-fill the background from a
    corner, invert it (giving just the holes), then OR that onto the
    original so only the interior holes get filled in - background stays."""
    h, w = image.shape
    flood = image.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(image, flood_inv)


# ---------------- Thinning / Thickening / Skeleton ----------------
def thinning(image):
    img = to_bool(image).astype(np.uint8)
    changed = True

    while changed:
        changed = False
        to_remove = []
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                if img[i, j] != 1:
                    continue

                p2 = img[i - 1, j]
                p3 = img[i - 1, j + 1]
                p4 = img[i, j + 1]
                p5 = img[i + 1, j + 1]
                p6 = img[i + 1, j]
                p7 = img[i + 1, j - 1]
                p8 = img[i, j - 1]
                p9 = img[i - 1, j - 1]

                neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                transitions = 0
                if p2 == 0 and p3 == 1:
                    transitions += 1
                if p3 == 0 and p4 == 1:
                    transitions += 1
                if p4 == 0 and p5 == 1:
                    transitions += 1
                if p5 == 0 and p6 == 1:
                    transitions += 1
                if p6 == 0 and p7 == 1:
                    transitions += 1
                if p7 == 0 and p8 == 1:
                    transitions += 1
                if p8 == 0 and p9 == 1:
                    transitions += 1
                if p9 == 0 and p2 == 1:
                    transitions += 1

                if 2 <= neighbors <= 6 and transitions == 1 and p2 * p4 * p6 == 0 and p2 * p4 * p8 == 0:
                    to_remove.append((i, j))

        for i, j in to_remove:
            img[i, j] = 0
            changed = True

        to_remove = []
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                if img[i, j] != 1:
                    continue

                p2 = img[i - 1, j]
                p3 = img[i - 1, j + 1]
                p4 = img[i, j + 1]
                p5 = img[i + 1, j + 1]
                p6 = img[i + 1, j]
                p7 = img[i + 1, j - 1]
                p8 = img[i, j - 1]
                p9 = img[i - 1, j - 1]

                neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                transitions = 0
                if p2 == 0 and p3 == 1:
                    transitions += 1
                if p3 == 0 and p4 == 1:
                    transitions += 1
                if p4 == 0 and p5 == 1:
                    transitions += 1
                if p5 == 0 and p6 == 1:
                    transitions += 1
                if p6 == 0 and p7 == 1:
                    transitions += 1
                if p7 == 0 and p8 == 1:
                    transitions += 1
                if p8 == 0 and p9 == 1:
                    transitions += 1
                if p9 == 0 and p2 == 1:
                    transitions += 1

                if 2 <= neighbors <= 6 and transitions == 1 and p2 * p4 * p6 == 0 and p2 * p6 * p8 == 0:
                    to_remove.append((i, j))

        for i, j in to_remove:
            img[i, j] = 0
            changed = True

    return to_uint8(img.astype(bool))


def thickening(image):
    inv = np.logical_not(to_bool(image))
    thinned_inv = thinning(to_uint8(inv))
    return to_uint8(np.logical_not(to_bool(thinned_inv)))


def skeleton(image):
    result = thinning(image)
    return result


# ---------------- Convex hull ----------------
def convex_hull(image):
    contours, _ = cv2.findContours(image.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    all_points = np.vstack(contours)  # combine every blob, not just the first
    hull = cv2.convexHull(all_points)
    drawing = np.zeros_like(image)
    cv2.drawContours(drawing, [hull], -1, 255, thickness=-1)
    return drawing


# ---------------- Visualization ----------------
def make_figure(image, results, output_path):
    items = [
        ("Original", image),
        ("Dilation", results["dilation"]),
        ("Erosion", results["erosion"]),
        ("Opening", results["opening"]),
        ("Closing", results["closing"]),
        ("Boundary", results["boundary"]),
        ("Region Fill", results["filled"]),
        ("Thinning", results["thinning"]),
        ("Thickening", results["thickening"]),
        ("Skeleton", results["skeleton"]),
        ("Convex Hull", results["hull"]),
    ]

    plt.figure(figsize=(13, 9))
    for index, (title, result) in enumerate(items, start=1):
        plt.subplot(3, 4, index)
        plt.imshow(result, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.show()
    plt.close()


def main():
    image, source_path = load_image()
    print("Source image:", source_path, "| shape:", image.shape)

    results = {}
    for name, fn in [
        ("dilation", dilation),
        ("erosion", erosion),
        ("opening", opening),
        ("closing", closing),
        ("boundary", boundary_detection),
        ("filled", region_fill),
        ("thinning", thinning),
        ("thickening", thickening),
        ("skeleton", skeleton),
        ("hull", convex_hull),
    ]:
        out = fn(image)
        results[name] = out
        print(f"[{name:10s}] foreground px = {int(np.sum(out == 255)):6d}  "
              f"(original = {int(np.sum(image == 255))})")

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab11_results.png")
    make_figure(image, results, output_path)
    print("\nSaved combined figure to:", output_path)


if __name__ == "__main__":
    main()