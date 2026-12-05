import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/patches/patches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")
plt.show()

N = 31
C = 10

k = N // 2

binary = np.zeros_like(img)



heigth, width = img.shape

for h in range(k , heigth - k):
    for w in range(k , width - k):

        window = img[h-k:h+k+1, w-k:w+k+1]
        mean_value = np.mean(window)
        T = mean_value - C
        if img[h,w] > T:
            binary[h,w] = 255


plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
plt.title("After processing image")
plt.show()