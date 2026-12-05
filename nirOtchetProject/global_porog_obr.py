import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/patches/patches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

print(img.shape)
print(img)



# Самописный вариант
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")
plt.show()

T = 145

binary = np.zeros_like(img)

height, width = img.shape
for h in range(height):
    for w in range(width):
        # Здесь необходимо проверить яркость пикселя
        # и записать результат в binary
        if img[h,w] > 145:
            binary[h,w] = 255

plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
plt.title("After func image")
plt.show()


# Тоже самое только с помощью numpy и в одну строку
binary_numpy = np.where(img > T, 255, 0).astype(np.uint8)

_, binary_cv2 = cv2.threshold(
    img, T, 255, cv2.THRESH_BINARY
)
# Сравнение нампай и вариант опенСВ
print("Python == NumPy:", np.array_equal(binary, binary_numpy))
print("Python == OpenCV:", np.array_equal(binary, binary_cv2))

fig, axes = plt.subplots(1, 4, figsize=(14, 4))

images = [img, binary, binary_numpy, binary_cv2]

titles = [
    "Original",
    "Python",
    "NumPy",
    "OpenCV"
]

for ax, image, title in zip(axes, images, titles):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig("threshold_comparison.png", dpi=300)
plt.show()

# Сравнение по уровням параметра Т - яркость пикселя, какая яркость лучше подходит для обнаружения
thresholds = [60, 80, 110, 145, 180]

fig, axes = plt.subplots(1, 6, figsize=(16, 4))

axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Original")
axes[0].axis("off")

for ax, T in zip(axes[1:], thresholds):

    binary = np.where(img > T, 255, 0).astype(np.uint8)

    ax.imshow(binary, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"T = {T}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("threshold_values.png", dpi=300)
plt.show()