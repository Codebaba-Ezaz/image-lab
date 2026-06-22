import cv2
import numpy as np
import matplotlib.pyplot as plt

# Function to display an image
def display_image(image, title="Image"):
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

# 1. Read an image
try:
    image = cv2.imread('image.jpg')
    if image is None:
        raise FileNotFoundError("Image not found. Make sure 'image.jpg' is in the same directory.")
    display_image(image, "Original Image")

    # 2. Increase the brightness of the image
    def increase_brightness(image, value=50):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v = cv2.add(v, value)
        v[v > 255] = 255
        final_hsv = cv2.merge((h, s, v))
        bright_image = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        return bright_image

    brighter_image = increase_brightness(image)
    display_image(brighter_image, "Brighter Image")

    # 3. Decrease the brightness of the image
    def decrease_brightness(image, value=50):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v = cv2.subtract(v, value)
        v[v < 0] = 0
        final_hsv = cv2.merge((h, s, v))
        darker_image = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        return darker_image

    darker_image = decrease_brightness(image)
    display_image(darker_image, "Darker Image")

except FileNotFoundError as e:
    print(e)
except Exception as e:
    print(f"An error occurred: {e}")
