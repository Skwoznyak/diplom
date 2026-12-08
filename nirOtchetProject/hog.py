import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "/Users/kirill/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/scratches/scratches_1.jpg"

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

height, width = img.shape

Gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=1)
Gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=1)

gradient = np.sqrt(Gx**2 + Gy**2)

direction = np.degrees(np.arctan2(Gy, Gx)) % 180

cell_size = 10
bins = 9

cells_y = height // cell_size
cells_x = width // cell_size
print('cells_x =', cells_x)

histograms = np.zeros((cells_y, cells_x, bins))

print(histograms.shape)

bin_width = 180 / bins

for h in range(cells_y):
    for w in range(cells_x):

        # собираем градиент
        cell_gradien = gradient[
            h*cell_size:(h+1)*cell_size,
            w*cell_size:(w+1)*cell_size
        ]

        # собираем поворот
        cell_direction = direction[
            h*cell_size:(h+1)*cell_size,
            w*cell_size:(w+1)*cell_size
        ]

        for i in range(cell_size):
            for j in range(cell_size):

                # теперь конкретно по каждой ячейке, что бы узнать угол и магнитуду
                angel = cell_direction[i,j]
                magnitude = cell_direction[i, j]

                # находим индекс бина, тоесть куда он попадет в нашей раскладке
                # при нашем bin_width 
                bin_index = int(angel // bin_width)

                # и когда мы знаем в каких градусах больше, то сможем понять в каком направлении увеличение пикселей
                # а сложение тут потому что bin_index у двух разных пикселей в ячейках может оказаться одинаковым
                histograms[h, w, bin_index] += magnitude


block_size = 2

blocks_y = cells_y - block_size + 1
blocks_x = cells_x - block_size + 1

print(blocks_y, blocks_x)

hog_features = []

for h in range(blocks_y):
    for w in range(blocks_x):

        block = histograms[
            h:h+block_size,
            w:w+block_size
        ]

        block_vector = block.ravel()

        norm = np.sqrt(np.sum(block_vector**2))

        normalized_block = block_vector / (norm + 1e-6)

        hog_features.extend(normalized_block)

hog_features = np.array(hog_features)

print(hog_features.shape)


# for h in range(blocks_y):
#     for w in range(blocks_x):

#         block = histograms[
#             h:h+block_size,
#             w:w+block_size
#         ]

#         # print("Весь блок:", block)
#         # print("Размер блока:", block.shape)

#         # print("Первая ячейка:", block[0, 0])
#         # print("Вторая ячейка:", block[0, 1])
#         # print("Третья ячейка:", block[1, 0])
#         # print("Четвертая ячейка:", block[1, 1])

#         # exit()

#         block_vector = block.ravel()

#         print(block_vector)
#         print(block_vector.shape)

#         # нормируем векторы
#         normirovka = np.sqrt(np.sum(block_vector**2))
#         normalized_block = block_vector / (normirovka + 1e-6)
#         print("Before:", block_vector)
#         print("Norm:", normirovka)
#         print("After:", normalized_block)

#         exit()

# print(block.shape)