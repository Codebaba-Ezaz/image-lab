import cv2
import numpy as np
from matplotlib import pyplot as plt

def single_threshold(image, threshold_value):
    """
    Applies single thresholding to an image.
    Pixels with intensity greater than the threshold are set to 255 (white),
    and the rest are set to 0 (black).
    """
    # Apply binary thresholding
    ret, thresholded_image = cv2.threshold(image, threshold_value, 255, cv2.THRESH_BINARY)
    return thresholded_image

def dual_threshold(image, lower_threshold, upper_threshold):
    """
    Applies dual thresholding to an image.
    Pixels within the range [lower_threshold, upper_threshold] are set to 255 (white),
    and the rest are set to 0 (black).
    """
    # Create a black image of the same size
    thresholded_image = np.zeros_like(image)
    # Set pixels within the threshold range to white
    thresholded_image[(image > lower_threshold) & (image < upper_threshold)] = 255
    return thresholded_image

def grayscale_thresholding(image, threshold_value):
    """
    Converts an image to grayscale and then applies single thresholding.
    """
    # Convert to grayscale if the image is not already
    if len(image.shape) > 2:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image
    
    # Apply binary thresholding
    ret, thresholded_image = cv2.threshold(gray_image, threshold_value, 255, cv2.THRESH_BINARY)
    return thresholded_image

def gray_level_slicing_approach1(image, lower_range, upper_range):
    """
    Gray level slicing (1st approach).
    Keeps the pixel values in a specified range and makes all other pixels black.
    """
    # Create a black image of the same size
    sliced_image = np.zeros_like(image)
    # Keep pixels within the specified range
    sliced_image[(image > lower_range) & (image < upper_range)] = 255
    return sliced_image

def gray_level_slicing_approach2(image, lower_range, upper_range, highlight_value=255):
    """
    Gray level slicing (2nd approach).
    Highlights a range of gray levels and keeps the rest of the image as is.
    """
    # Copy the original image
    sliced_image = image.copy()
    # Highlight pixels within the specified range
    sliced_image[(image > lower_range) & (image < upper_range)] = highlight_value
    return sliced_image

def main():
    """
    Main function to demonstrate the image processing techniques.
    """
    # Load an image - replace 'image.jpg' with the path to your image
    # For demonstration, a sample gradient image is created.
    # You should replace this with your own image.
    try:
        image = cv2.imread('image.jpg', 0) # Load as grayscale
        if image is None:
            raise FileNotFoundError("image.jpg not found. Creating a sample gradient image.")
    except (FileNotFoundError, Exception):
        print("Could not load image.jpg. Creating a sample gradient image for demonstration.")
        image = np.arange(256, dtype=np.uint8).reshape(1, -1)
        image = np.repeat(image, 256, axis=0)


    # --- Thresholding ---
    single_thresh_img = single_threshold(image, 127)
    dual_thresh_img = dual_threshold(image, 80, 180)
    grayscale_thresh_img = grayscale_thresholding(image, 127) # Assuming image is already grayscale

    # --- Gray Level Slicing ---
    slicing_1_img = gray_level_slicing_approach1(image, 100, 200)
    slicing_2_img = gray_level_slicing_approach2(image, 100, 200)

    # --- Displaying Results ---
    titles = [
        'Original Image', 'Single Thresholding', 'Dual Thresholding',
        'Grayscale Thresholding', 'Gray Level Slicing (1st Approach)',
        'Gray Level Slicing (2nd Approach)'
    ]
    images = [
        image, single_thresh_img, dual_thresh_img,
        grayscale_thresh_img, slicing_1_img, slicing_2_img
    ]

    plt.figure(figsize=(15, 10))
    for i in range(len(images)):
        plt.subplot(2, 3, i + 1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.xticks([]), plt.yticks([])
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
