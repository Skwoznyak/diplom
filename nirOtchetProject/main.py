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
        Gy = np.sum(window * kernel_y)

        gradient_x[h, w] = Gx
        gradient_y[h, w] = Gy

        G = np.sqrt(Gx**2 + Gy**2)
        gradient[h, w] = G

plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")

plt.subplot(2, 2, 2)
plt.imshow(np.abs(gradient_x), cmap="gray")
plt.title("Sobel Gx")

plt.subplot(2, 2, 3)
plt.imshow(np.abs(gradient_y), cmap="gray")
plt.title("Sobel Gy")

plt.subplot(2, 2, 4)
plt.imshow(gradient, cmap="gray")
plt.title("Sobel magnitude")

plt.tight_layout()
plt.savefig("sobel_gradients.png", dpi=300)
plt.show()


plt.imshow(gradient, cmap="gray")
plt.title("Sobel gradient")
plt.colorbar()
plt.show()