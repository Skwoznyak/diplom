import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/scratches/scratches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

kernel_gaussian = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
]) / 16

blurred = np.zeros_like(img, dtype=np.float64)

N = 3
k = N // 2

padded_img = np.pad(img, k, mode="edge")

height, width = img.shape

for h in range(height):
    for w in range(width):

        window = padded_img[h:h+N, w:w+N]

        # Применяем ядро
        g = np.sum(window * kernel_gaussian)

        # Записываем результат в blurred
        blurred[h,w] = g


plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original")

plt.subplot(1, 2, 2)
plt.imshow(blurred, cmap="gray", vmin=0, vmax=255)
plt.title("Gaussian blur")

plt.tight_layout()
plt.show()

kernel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

kernel_y = kernel_x.T

gradient_x = np.zeros_like(img, dtype=np.float64)
gradient_y = np.zeros_like(img, dtype=np.float64)

gradient = np.zeros_like(img, dtype=np.float64)
direction = np.zeros_like(img, dtype=np.float64)

padded_blurred = np.pad(blurred, k, mode="edge")

for h in range(height):
    for w in range(width):

        window = padded_blurred[h:h+N, w:w+N]

        Gx = np.sum(window * kernel_x)
        Gy = np.sum(window * kernel_y)

        gradient_x[h, w] = Gx
        gradient_y[h, w] = Gy

        gradient[h, w] = np.sqrt(Gx**2 + Gy**2)

        direction[h, w] = np.arctan2(Gy, Gx)

direction = np.degrees(direction)

plt.imshow(gradient, cmap="gray")
plt.title("Sobel after Gaussian blur")
plt.colorbar()
plt.show()

direction = direction % 180
nms = np.zeros_like(gradient)

for h in range(1, height - 1):
    for w in range(1, width - 1):

        angle = direction[h, w]
        current = gradient[h, w]

        if angle < 22.5 or angle >= 157.5:
            neighbor_1 = gradient[h, w-1]
            neighbor_2 = gradient[h, w+1]

        elif angle < 67.5:
            # Направление 45°
            neighbor_1 = gradient[h-1, w-1]
            neighbor_2 = gradient[h+1, w+1]

        elif angle < 112.5:
            # Направление 90°
            neighbor_1 = gradient[h+1, w]
            neighbor_2 = gradient[h-1, w]

        else:
            # Направление 135°
            neighbor_1 = gradient[h-1, w+1]
            neighbor_2 = gradient[h+1, w-1]

        if current >= neighbor_1 and current >= neighbor_2:
            nms[h, w] = current


plt.imshow(nms, cmap="gray")
plt.title("Non-Maximum Suppression")
plt.colorbar()
plt.show()

# низкий и высокий пороги
low_threshold = 20
high_threshold = 50

weak = 75
strong = 255

thresholded = np.zeros_like(nms, dtype=np.uint8)

for h in range(height):
    for w in range(width):

        current = nms[h, w]

        # Если граница сильная, записываем 255
        if current >= high_threshold:
            thresholded[h,w] = strong
            continue

        # Если граница слабая, записываем 75
        elif low_threshold <= current <= high_threshold:
            thresholded[h,w] = weak
            continue

        # Иначе оставляем 0
        else:
            thresholded[h,w] = 0
            continue


plt.imshow(thresholded, cmap="gray", vmin=0, vmax=255)
plt.title("Double threshold")
plt.show()


# добавляе гистерезис
edges = thresholded.copy()

stack = list(zip(*np.where(edges == strong)))

neighbors = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

while stack:

    h, w = stack.pop()

    for dh, dw in neighbors:

        nh = h + dh
        nw = w + dw

        # проверяем границы изображения
        if 0 <= nh < height and 0 <= nw < width:

            # Проверяем, является ли сосед слабым
            if edges[nh, nw] == weak:
                

            # Превращаем его в сильного
                edges[nh, nw] = strong

            # Добавляем его координаты в стек
                stack.append((nh,nw))

# удаление слабых без сильных соседей
edges[edges == weak] = 0

plt.imshow(edges, cmap="gray", vmin=0, vmax=255)
plt.title("Canny edge detection")
plt.colorbar()
plt.show()

#проверка, что значения или 0 или 255
print('---')
print(np.unique(edges))

# сравнение с openCV
blurred_cv2 = cv2.GaussianBlur(
    img,
    (3, 3),
    sigmaX=0,
    borderType=cv2.BORDER_REPLICATE
)

edges_cv2 = cv2.Canny(
    blurred_cv2,
    threshold1=20,
    threshold2=50,
    apertureSize=3,
    L2gradient=True
)

different = np.count_nonzero(edges != edges_cv2)

agreement = (1 - different / edges.size) * 100

print("Equal:", np.array_equal(edges, edges_cv2))
print("Different pixels:", different)
print(f"Agreement: {agreement:.2f}%")

intersection = np.count_nonzero(
    (edges == 255) & (edges_cv2 == 255)
)

union = np.count_nonzero(
    (edges == 255) | (edges_cv2 == 255)
)

iou = intersection / union if union > 0 else 1.0

print(f"IoU: {iou * 100:.2f}%")

plt.figure(figsize=(12, 8))

images = [
    img,
    blurred,
    gradient,
    nms,
    edges,
    edges_cv2
]

titles = [
    "Original",
    "Gaussian blur",
    "Sobel gradient",
    "NMS",
    "Canny Python",
    "Canny OpenCV"
]

for i in range(len(images)):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig("canny_comparison.png", dpi=300)
plt.show()