import os
import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    image_path = os.path.join(base_dir, "image.jpg")

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if gray is not None:
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        return gray, binary, image_path

    image = np.zeros((140, 140), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (100, 100), 255, -1)
    cv2.circle(image, (70, 70), 30, 255, -1)

    return image, image, "generated sample"


def largest_contour(binary):
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return None

    return max(contours, key=cv2.contourArea)


def freeman_chain_code(binary):

    contour = largest_contour(binary)

    if contour is None:
        return []

    points = contour.reshape(-1, 2)

    chain = []

    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]

        dx = x2 - x1
        dy = y2 - y1

        directions = {
            (1, 0): 0,
            (1, -1): 1,
            (0, -1): 2,
            (-1, -1): 3,
            (-1, 0): 4,
            (-1, 1): 5,
            (0, 1): 6,
            (1, 1): 7,
        }

        dx = np.sign(dx)
        dy = np.sign(dy)

        if (dx, dy) in directions:
            chain.append(directions[(dx, dy)])

    return chain


def draw_chain(binary):

    contour = largest_contour(binary)

    canvas = np.zeros_like(binary)

    if contour is not None:
        cv2.drawContours(canvas, [contour], -1, 255, 1)

    return canvas


def hog_features(image):

    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)

    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    angle[angle >= 180] -= 180

    bins = np.arange(0, 181, 20)

    hist, _ = np.histogram(
        angle.ravel(),
        bins=bins,
        weights=magnitude.ravel(),
    )

    hist = hist / (hist.sum() + 1e-6)

    return hist


def local_binary_pattern(image):

    rows, cols = image.shape

    result = np.zeros_like(image)

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):

            center = image[r, c]

            code = 0

            neighbours = [
                (r - 1, c - 1),
                (r - 1, c),
                (r - 1, c + 1),
                (r, c + 1),
                (r + 1, c + 1),
                (r + 1, c),
                (r + 1, c - 1),
                (r, c - 1),
            ]

            for rr, cc in neighbours:
                code <<= 1
                if image[rr, cc] >= center:
                    code |= 1

            result[r, c] = code

    return result


def skeleton(binary):

    img = binary.copy()

    skel = np.zeros(img.shape, np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_CROSS,
        (3, 3),
    )

    while True:

        eroded = cv2.erode(img, kernel)

        temp = cv2.dilate(eroded, kernel)

        temp = cv2.subtract(img, temp)

        skel = cv2.bitwise_or(skel, temp)

        img = eroded.copy()

        if cv2.countNonZero(img) == 0:
            break

    return skel


def convex_hull(binary):

    contour = largest_contour(binary)

    drawing = np.zeros_like(binary)

    if contour is None:
        return drawing

    hull = cv2.convexHull(contour)

    cv2.drawContours(
        drawing,
        [hull],
        -1,
        255,
        -1,
    )

    return drawing


def bounding_box(binary):

    contour = largest_contour(binary)

    if contour is None:
        return (0, 0, 0, 0)

    return cv2.boundingRect(contour)


def make_figure(original, results, output_path):

    items = [
        ("Original", original),
        ("Chain Code", results["chain"]),
        ("HOG", results["hog"]),
        ("LBP", results["lbp"]),
        ("Skeleton", results["skeleton"]),
        ("Convex Hull", results["hull"]),
    ]

    plt.figure(figsize=(14, 8))

    for i, (title, img) in enumerate(items, start=1):

        plt.subplot(2, 3, i)

        plt.imshow(img, cmap="gray")

        plt.title(title)

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(output_path, dpi=150)

    plt.show()


def main():

    gray, binary, source = load_image()

    chain = freeman_chain_code(binary)

    hog = hog_features(gray)

    lbp = local_binary_pattern(gray)

    skel = skeleton(binary)

    hull = convex_hull(binary)

    box = bounding_box(binary)

    results = {
        "chain": draw_chain(binary),
        "hog": np.tile(hog.reshape(1, -1), (80, 1)),
        "lbp": lbp,
        "skeleton": skel,
        "hull": hull,
    }

    output = os.path.join(
        os.path.dirname(__file__),
        "lab12_results.png",
    )

    make_figure(gray, results, output)

    print("Source:", source)
    print("Chain Code:")
    print(chain)
    print()
    print("HOG:")
    print(hog)
    print()
    print("Bounding Box:", box)
    print()
    print("Saved:", output)


if __name__ == "__main__":
    main()