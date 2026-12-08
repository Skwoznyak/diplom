import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/scratches/scratches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

plt.imshow(img, cmap="gray")
plt.title("Original image")
plt.colorbar()
plt.show()

N = 31
k = N // 2

sigma = 5
theta = np.radians(0)
# theta = np.radians(90)
lambd = 8
gamma = 0.5
psi = 0

kernel = np.zeros((N, N), dtype=np.float64)

for h in range(N):
    for w in range(N):

        x = w - k
        y = h - k

        x_theta = x * np.cos(theta) + y * np.sin(theta)

        y_theta = -x * np.sin(theta) + y * np.cos(theta)

        gaussian = np.exp(
            -(x_theta**2 + gamma**2 * y_theta**2)
            / (2 * sigma**2)
        )

        sinusoid = np.cos(
            2 * np.pi * x_theta / lambd + psi
        )

        kernel[h, w] = gaussian * sinusoid


plt.imshow(kernel, cmap="gray")
plt.title("Gabor kernel")
plt.colorbar()
plt.show()

kernel = kernel - np.mean(kernel)

height, width = img.shape
gabor = np.zeros_like(img, dtype=np.float64)
padded_img = np.pad(img, k, mode="edge")

for h in range(height):
    for w in range(width):

        window = padded_img[h:h+N, w:w+N]

        g = np.sum(window * kernel)

        gabor[h, w] = g

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(kernel, cmap="gray")
plt.title("Gabor kernel")

plt.subplot(1, 3, 3)
plt.imshow(np.abs(gabor), cmap="gray")
plt.title("Gabor response")

plt.tight_layout()
plt.show()
