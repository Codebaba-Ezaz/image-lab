import cv2
import numpy as np
import matplotlib.pyplot as plt

# Function to display an image
def display_image(image, title="Image", cmap=None):
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.show()

try:
    # Load the image
    image = cv2.imread('image.jpg')
    if image is None:
        raise FileNotFoundError("Image not found. Make sure 'image.jpg' is in the same directory.")

    # 1. Convert RGB image to Grayscale image
    grayscale_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    display_image(grayscale_image, "Grayscale Image", cmap='gray')

    # 2. Convert Grayscale to Binary image
    _, binary_image = cv2.threshold(grayscale_image, 127, 255, cv2.THRESH_BINARY)
    display_image(binary_image, "Binary Image", cmap='gray')

    # 3. Reduce the levels of a grayscale image
    def reduce_levels(image, levels):
        factor = 256 // levels
        reduced_image = (image // factor) * factor
        return reduced_image

    # Reduce to 64 levels
    reduced_64 = reduce_levels(grayscale_image, 64)
    display_image(reduced_64, "64 Levels", cmap='gray')

    # Reduce to 32 levels
    reduced_32 = reduce_levels(grayscale_image, 32)
    display_image(reduced_32, "32 Levels", cmap='gray')

    # Reduce to 16 levels
    reduced_16 = reduce_levels(grayscale_image, 16)
    display_image(reduced_16, "16 Levels", cmap='gray')

except FileNotFoundError as e:
    print(e)
except Exception as e:
    print(f"An error occurred: {e}")
