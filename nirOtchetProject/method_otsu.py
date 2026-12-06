import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/patches/patches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

plt.hist(img.ravel(), bins=256, range=(0, 256))

plt.xlabel("Pixel intensity")
plt.ylabel("Pixel count")
plt.title("Image histogram")

plt.show()

plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title(f"Image before treshold")
plt.show()

# делает из матрицы вектор
pixels = img.ravel()

print(pixels)
print(pixels.shape)

max_variance = -1
best_T = 0

thresholds = []
variances = []

for T in range(256):

    class_0 = pixels[pixels <= T]
    class_1 = pixels[pixels > T]

    if len(class_0) == 0 or len(class_1) == 0:
        continue

    w0 = len(class_0) / len(pixels)
    w1 = len(class_1) / len(pixels)

    m0 = np.mean(class_0)
    m1 = np.mean(class_1)

    variance = w0 * w1 * (m0 - m1)**2

    thresholds.append(T)
    variances.append(variance)

    if variance > max_variance:
        max_variance = variance
        best_T = T

    print(T, variance)

plt.figure(figsize=(8, 4))

plt.plot(thresholds, variances)

plt.axvline(best_T, color="red", linestyle="--",
            label=f"T = {best_T}")

plt.scatter(best_T, max_variance, color="red")

plt.xlabel("Threshold")
plt.ylabel("Between-class variance")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("otsu_variance.png", dpi=300)
plt.show()

print('---')
print('max = ', best_T, max_variance)

binary = np.where(img > best_T, 255, 0).astype(np.uint8)

plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
plt.title(f"Otsu threshold: {best_T}")
plt.show()

# реализация от openCV
T_cv2, binary_cv2 = cv2.threshold(
    img,
    0,
    255,
    cv2.THRESH_BINARY | cv2.THRESH_OTSU
)

print("Python threshold:", best_T)
print("OpenCV threshold:", T_cv2)

print("Equal:", np.array_equal(binary, binary_cv2))

different = np.count_nonzero(binary != binary_cv2)

print("Different pixels:", different)