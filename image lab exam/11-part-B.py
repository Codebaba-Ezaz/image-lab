import cv2
import numpy as np
import matplotlib.pyplot as plt
image = cv2.imread('image.jpg', 0)
r, c = image.shape[0], image.shape[1]
mn, mx = 255, 0
for i in range(r):
    for j in range(c):
        px = image[i][j]
        if px < mn:
            mn = px
        if px > mx:
            mx = px
output = np.zeros((r, c), dtype=np.uint8)
for i in range(r):
    for j in range(c):
        px = image[i][j]
        st = (px - mn) * 255.0 / (mx - mn)
        output[i][j] = st
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.imshow(image, cmap='gray')
ax1.set_title('Original Image')
ax1.axis('off')
ax2.imshow(output, cmap='gray')
ax2.set_title('Contrast Stretched Image')
ax2.axis('off')
plt.tight_layout()
plt.show()
cv2.imwrite('stretched_image.jpg', output)
