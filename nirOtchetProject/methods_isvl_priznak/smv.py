import cv2
import numpy as np

from pathlib import Path
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

dataset = Path(
    "/Users/kirill/.cache/kagglehub/datasets/"
    "kaustubhdikshit/neu-surface-defect-database/"
    "versions/1/NEU-DET/train/images"
)

classes = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

def extract_features(img):
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(10, 10),
        cells_per_block=(2, 2),
        block_norm="L2",
        feature_vector=True
    )

X = []
y = []

for class_name in classes:
    folder = dataset / class_name

    for path in folder.glob("*.jpg"):

        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        features = extract_features(img)

        X.append(features)
        y.append(class_name)

    print("Processed:", class_name)

X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)


# тренировка
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# обучение
model = LinearSVC(max_iter=10000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")

print(classification_report(y_test, y_pred))


import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("HOG + SVM Confusion Matrix")
plt.tight_layout()
plt.savefig("svm_confusion_matrix.png", dpi=300)
plt.show()