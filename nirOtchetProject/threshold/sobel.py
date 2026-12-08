import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/scratches/scratches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")
plt.show()

kernel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

kernel_y = kernel_x.T

# создание результирующих матриц
gradient_x = np.zeros_like(img, dtype=np.float64)
gradient_y = np.zeros_like(img, dtype=np.float64)

gradient = np.zeros_like(img, dtype=np.float64)


# обходим изображение в цикле
N = 3
k = N // 2

padded_img = np.pad(img, k, mode="edge") # паддинг, тоесть растягиванием крайние столбцы и строки, для построение локальных окон

height, width = img.shape

for h in range(height):
    for w in range(width):

        window = padded_img[h:h+N, w:w+N]

        Gx = np.sum(window * kernel_x)
        print('window = ',window)
        print('kernel_x = ', kernel_x)
        Gy = np.sum(window * kernel_y)

        gradient_x[h, w] = Gx
        print('gradient_x = ',gradient_x,'-----', gradient_x[h,w])
        gradient_y[h, w] = Gy

        G = np.sqrt(Gx**2 + Gy**2)
        gradient[h, w] = G
        print('gradient total =', gradient, '------', gradient[h, w])

# plt.figure(figsize=(12, 10))

# plt.subplot(2, 2, 1)
# plt.imshow(img, cmap="gray", vmin=0, vmax=255)
# plt.title("Original image")

# plt.subplot(2, 2, 2)
# plt.imshow(np.abs(gradient_x), cmap="gray")
# plt.title("Sobel Gx")

# plt.subplot(2, 2, 3)
# plt.imshow(np.abs(gradient_y), cmap="gray")
# plt.title("Sobel Gy")

# plt.subplot(2, 2, 4)
# plt.imshow(gradient, cmap="gray")
# plt.title("Sobel magnitude")

# plt.tight_layout()
# plt.savefig("sobel_gradients.png", dpi=300)
# plt.show()


# plt.imshow(gradient, cmap="gray")
# plt.title("Sobel gradient")
# plt.colorbar()
# plt.show()

# T = 50

# binary = np.where(gradient > T, 255, 0).astype(np.uint8)

# plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
# plt.title(f"Sobel threshold: {T}")
# plt.show()

# thresholds = [10, 20, 30, 50, 80, 120]

# plt.figure(figsize=(12, 8))

# for i, T in enumerate(thresholds):

#     binary = np.where(gradient > T, 255, 0).astype(np.uint8)

#     plt.subplot(2, 3, i + 1)
#     plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
#     plt.title(f"T = {T}")

# plt.tight_layout()
# plt.savefig("sobel_thresholds.png", dpi=300)
# plt.show()

# Gx_cv2 = cv2.Sobel(
#     img, cv2.CV_64F, 1, 0,
#     ksize=3,
#     borderType=cv2.BORDER_REPLICATE
# )

# Gy_cv2 = cv2.Sobel(
#     img, cv2.CV_64F, 0, 1,
#     ksize=3,
#     borderType=cv2.BORDER_REPLICATE
# )

# padded_img = np.pad(img, k, mode="edge")

# gradient_cv2 = np.sqrt(Gx_cv2**2 + Gy_cv2**2)

# print("Gx equal:", np.array_equal(gradient_x, Gx_cv2))
# print("Gy equal:", np.array_equal(gradient_y, Gy_cv2))

# print("Magnitude equal:", np.array_equal(
#     gradient, gradient_cv2
# ))

# print("Max difference:", np.max(
#     np.abs(gradient - gradient_cv2)
# ))