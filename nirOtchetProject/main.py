import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/patches/patches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")
plt.show()


def adaptive_threshold(img, N, C):
    k = N // 2

    binary = np.zeros_like(img)
    padded_img = np.pad(img, k, mode="edge")

    height, width = img.shape

    for h in range(height):
        for w in range(width):

            window = padded_img[h:h+N, w:w+N]

            mean_value = np.mean(window)

            T = mean_value - C

            if img[h, w] > T:
                binary[h, w] = 255

    return binary

sizes = [3, 11, 21, 31, 51, 71]
C = 10

fig, axes = plt.subplots(2, 3, figsize=(9, 6))

axes = axes.flatten()

for ax, N in zip(axes, sizes):

    binary = adaptive_threshold(img, N, C)

    ax.imshow(binary, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"N = {N}, C = {C}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("adaptive_window_sizes.png", dpi=300)
plt.show()