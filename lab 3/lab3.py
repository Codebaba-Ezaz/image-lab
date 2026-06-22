import cv2
import numpy as np
import matplotlib.pyplot as plt

# Function to display an image
def display_image(image, title="Image", cmap=None):
    if cmap:
        plt.imshow(image, cmap=cmap)
    else:
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

try:
    # Load the image
    image = cv2.imread('image.jpg')
    if image is None:
        raise FileNotFoundError("Image not found. Make sure 'image.jpg' is in the same directory.")

    # Ensure the image is grayscale for some operations
    grayscale_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # --- Monadic Operations ---

    # 1. Adding a constant
    added_image = cv2.add(grayscale_image, 50)
    display_image(added_image, "Added Constant", cmap='gray')

    # 2. Subtracting a constant
    subtracted_image = cv2.subtract(grayscale_image, 50)
    display_image(subtracted_image, "Subtracted Constant", cmap='gray')

    # 3. Negative
    negative_image = 255 - grayscale_image
    display_image(negative_image, "Negative", cmap='gray')

    # 4. Multiplying by a constant
    multiplied_image = cv2.multiply(grayscale_image, 1.5)
    display_image(multiplied_image, "Multiplied by Constant", cmap='gray')

    # 5. Divide into a constant (This is unusual, usually it's divide by a constant)
    # Assuming it means constant / image
    # To avoid division by zero, we add a small epsilon
    divided_into_image = 255 / (grayscale_image + 1e-6)
    divided_into_image = np.clip(divided_into_image, 0, 255).astype(np.uint8)
    display_image(divided_into_image, "Divided into Constant", cmap='gray')


    # 6. Divide by a constant
    divided_by_image = grayscale_image / 1.5
    divided_by_image = np.clip(divided_by_image, 0, 255).astype(np.uint8)
    display_image(divided_by_image, "Divided by Constant", cmap='gray')

    # --- Bitwise Operations ---
    # Create a second image for bitwise operations
    mask = np.zeros_like(grayscale_image)
    rows, cols = mask.shape
    cv2.rectangle(mask, (cols//4, rows//4), (3*cols//4, 3*rows//4), 255, -1)

    # 7. AND
    and_image = cv2.bitwise_and(grayscale_image, mask)
    display_image(and_image, "AND Operation", cmap='gray')

    # 8. OR
    or_image = cv2.bitwise_or(grayscale_image, mask)
    display_image(or_image, "OR Operation", cmap='gray')

    # 9. XOR
    xor_image = cv2.bitwise_xor(grayscale_image, mask)
    display_image(xor_image, "XOR Operation", cmap='gray')


except FileNotFoundError as e:
    print(e)
except Exception as e:
    print(f"An error occurred: {e}")
