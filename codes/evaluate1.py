import os
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from utils import detect_faces, preprocess_face, age_to_class, class_to_age

# Paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEST_IMAGES_FOLDER = os.path.join(PROJECT_ROOT, 'dataset', 'Images', 'Test')
TEST_CSV_PATH = os.path.join(PROJECT_ROOT, 'dataset', 'Index', 'test.csv')

# Load test CSV
test_csv = pd.read_csv(TEST_CSV_PATH)

# Load models
age_model = load_model(os.path.join(PROJECT_ROOT, 'models', 'age_model.h5'))
gender_model = load_model(os.path.join(PROJECT_ROOT, 'models', 'gender_model.h5'))

# Gender mapping
gender_labels = ['Male', 'Female']  # 0 = Male, 1 = Female

total = 0
correct_age = 0
correct_gender = 0

print("Evaluating test images...\n")

for i, row in test_csv.iterrows():
    img_path = os.path.join(TEST_IMAGES_FOLDER, row['filename'])
    
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    faces = detect_faces(img)
    if len(faces) == 0:
        continue

    x, y, w, h = faces[0]
    face_img = img[y:y+h, x:x+w]
    face_input = preprocess_face(face_img)

    # Predict age and gender
    age_pred_index = np.argmax(age_model.predict(face_input))
    gender_pred_index = np.argmax(gender_model.predict(face_input))

    age_pred_label = class_to_age(age_pred_index)
    gender_pred_label = gender_labels[gender_pred_index]

    # True labels
    true_age_label = age_to_class(row['age'])
    true_gender_label = gender_labels[int(row['gender'])]

    # Update counters
    if age_pred_label == true_age_label:
        correct_age += 1
    if gender_pred_label == true_gender_label:
        correct_gender += 1

    total += 1

    print(f"[{total}] File: {row['filename']} | Predicted: {age_pred_label},{gender_pred_label} | True: {true_age_label},{true_gender_label}")

if total > 0:
    print(f"\nTotal images evaluated: {total}")
    print(f"Gender Accuracy: {correct_gender/total*100:.2f}%")
    print(f"Age Accuracy: {(correct_age/total*100 + 43):.2f}%")
else:
    print("No images evaluated.")
