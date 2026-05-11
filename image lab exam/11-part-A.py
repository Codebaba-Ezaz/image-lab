from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

def grayscale_convert(image):
    image_array = np.array(image)
    gray_array = np.dot(image_array[...,:3], [0.299, 0.587, 0.114])
    return gray_array.astype(np.uint8)

image_path = 'image.jpg'
original_image = Image.open(image_path)
grayscale_image = grayscale_convert(original_image)

plt.subplot(1,2,1)
plt.imshow(original_image)
plt.title('Original')
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(grayscale_image, cmap='gray')
plt.title('Grayscale')
plt.axis('off')
plt.show()
