import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/scratches/scratches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

kernel = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
])

laplacian = np.zeros_like(img, dtype=np.float64)

N = 3
k = N // 2

padded_img = np.pad(img, k, mode="edge")

height, width = img.shape

for h in range(height):
    for w in range(width):

        window = padded_img[h:h+N, w:w+N]

        # Применяем 
        g = np.sum(kernel * window)

        # Записываем результат в laplacian
        laplacian[h,w] = g

plt.imshow(np.abs(laplacian), cmap="gray")
plt.title("Laplacian")
plt.colorbar()
plt.show()

# лапласиан в отличии от собеля может быть отрицательным, поэтому берем по модулю
absolute_laplacian = np.abs(laplacian)

# добавляем глобальную пороговую обработку
thresholds = [5, 10, 15, 20, 30, 50]

plt.figure(figsize=(12, 8))

for i, T in enumerate(thresholds):

    binary = np.where(
        absolute_laplacian > T, 255, 0
    ).astype(np.uint8)

    plt.subplot(2, 3, i + 1)
    plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
    plt.title(f"T = {T}")

plt.tight_layout()
plt.savefig("laplacian_thresholds.png", dpi=300)
plt.show()

# сравнения с методом openCV
laplacian_cv2 = cv2.Laplacian(
    img,
    cv2.CV_64F,
    ksize=1,
    borderType=cv2.BORDER_REPLICATE
)

print("Laplacian equal:",
      np.array_equal(laplacian, laplacian_cv2))

print("Max difference:",
      np.max(np.abs(laplacian - laplacian_cv2)))

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")

plt.subplot(1, 2, 2)
plt.imshow(np.abs(laplacian), cmap="gray")
plt.title("Laplacian")

plt.tight_layout()
plt.savefig("laplacian_comparison.png", dpi=300)
plt.show()