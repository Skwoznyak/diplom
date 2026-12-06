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

N = 71

constants = [0, 5, 10, 15, 20, 30]

fig, axes = plt.subplots(2, 3, figsize=(9, 6))

axes = axes.flatten()

for ax, C in zip(axes, constants):

    binary = adaptive_threshold(img, N, C)

    ax.imshow(binary, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"N = {N}, C = {C}")
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "adaptive_constants.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

N = 71
C = 20

binary_python = adaptive_threshold(img, N, C)

binary_cv2 = cv2.adaptiveThreshold(
    img,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    N,
    C
)

print("Equal:", np.array_equal(binary_python, binary_cv2))

different = np.count_nonzero(binary_python != binary_cv2)

accuracy = (1 - different / img.size) * 100

print("Different pixels:", different)
print(f"Pixel agreement: {accuracy:.2f}%")

binary_global = np.where(img > 110, 255, 0).astype(np.uint8)

fig, axes = plt.subplots(2, 2, figsize=(8, 8))

axes = axes.flatten()

images = [
    img,
    binary_global,
    binary_python,
    binary_cv2
]

titles = [
    "Original",
    "Global, T = 110",
    "Adaptive Python",
    "Adaptive OpenCV"
]

for ax, image, title in zip(axes, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "adaptive_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()