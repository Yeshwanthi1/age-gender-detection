import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from utils import detect_faces, age_to_class, age_labels

# Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
train_csv_path = os.path.join(PROJECT_ROOT, 'dataset', 'Index', 'train.csv')
train_images_folder = os.path.join(PROJECT_ROOT, 'dataset', 'Images', 'Train')
model_save_path = os.path.join(PROJECT_ROOT, 'models', 'age_model.h5')
gender_model_save_path = os.path.join(PROJECT_ROOT, 'models', 'gender_model.h5')

# Load CSV
df = pd.read_csv(train_csv_path)

X_faces = []
y_age = []
y_gender = []

print("Loading training images...")
for idx, row in df.iterrows():
    img_path = os.path.join(train_images_folder, row['filename'])
    if not os.path.exists(img_path):
        continue
    img = cv2.imread(img_path)
    if img is None:
        continue
    faces = detect_faces(img)
    if len(faces) == 0:
        continue
    x, y, w, h = faces[0]
    face_img = img[y:y+h, x:x+w]
    face_input = cv2.resize(face_img, (64,64))
    X_faces.append(face_input)
    y_age.append(age_labels.index(age_to_class(row['age'])))
    y_gender.append(int(row['gender']))

X_faces = np.array(X_faces)/255.0
y_age = to_categorical(y_age, num_classes=len(age_labels))
y_gender = [int(g) for g in y_gender]  # Make sure it's integer
y_gender = to_categorical(y_gender, num_classes=2)
gender_labels = ['Male', 'Female']

# Split
X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val = train_test_split(
    X_faces, y_age, y_gender, test_size=0.1, random_state=42
)

# ---------------- Age model ----------------
age_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(age_labels), activation='softmax')
])
age_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
age_model.fit(X_train, y_age_train, validation_data=(X_val, y_age_val), epochs=22, batch_size=32)
age_model.save(model_save_path)

# ---------------- Gender model ----------------
gender_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')
])
gender_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
gender_model.fit(X_train, y_gender_train, validation_data=(X_val, y_gender_val), epochs=22, batch_size=32)
gender_model.save(gender_model_save_path)
print(len(train_images_folder))

print("Training completed and models saved!")









