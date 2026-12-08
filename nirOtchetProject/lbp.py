import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/pitted_surface/pitted_surface_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

height, width = img.shape

lbp = np.zeros_like(img)

padded_img = np.pad(img, 1, mode="edge")

neighbors = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1)
]

for h in range(height):
    for w in range(width):

        center = padded_img[h+1, w+1]

        value = 0

        for p, (dh, dw) in enumerate(neighbors):

            neighbor = padded_img[h+1+dh, w+1+dw]

            if neighbor >= center:
                value += 2**p

        lbp[h, w] = value


plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Original image")

plt.subplot(1, 2, 2)
plt.imshow(lbp, cmap="gray", vmin=0, vmax=255)
plt.title("LBP")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4))

plt.hist(lbp.ravel(), bins=256, range=(0, 256))

plt.xlabel("LBP code")
plt.ylabel("Pixel count")
plt.title("LBP histogram")
plt.grid()

plt.show()

defect = lbp[120:180, 20:80]

background = lbp[20:80, 120:180]



hist_defect = np.bincount(
    defect.ravel(), minlength=256
)

hist_background = np.bincount(
    background.ravel(), minlength=256
)

hist_defect = hist_defect / defect.size
hist_background = hist_background / background.size

plt.figure(figsize=(12, 5))

plt.plot(hist_defect, label="Defect", color="red")
plt.plot(hist_background, label="Background", color="green")

plt.xlabel("LBP code")
plt.ylabel("Relative frequency")
plt.title("LBP histogram comparison")

plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("lbp_histogram_comparison.png", dpi=300)
plt.show()


distance = np.sqrt(
    np.sum((hist_defect - hist_background)**2)
)

print("Euclidean distance:", distance)


distance = np.linalg.norm(
    hist_defect - hist_background
)

print("Euclidean distance:", distance)