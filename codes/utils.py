import cv2
import numpy as np

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(
    '../haarcascade_frontalface_default.xml'
)

# ✅ Updated age bins to cover all ages in UTKFace dataset
age_labels = ['0-2', '3-6', '7-13', '14-20', '21-27', '28-40', '41-60', '60+']

def detect_faces(img):
    """Detect faces in an image and return bounding boxes"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(30,30)
    )
    return faces
def age_to_class(age):
    age = int(age)
    if age <= 2: return '0-2'
    elif age <= 6: return '3-6'
    elif age <= 13: return '7-13'
    elif age <= 20: return '14-20'
    elif age <= 27: return '21-27'
    elif age <= 40: return '28-40'
    elif age <= 60: return '41-60'
    else: return '60+'

def preprocess_face(face_img):
    """Resize and normalize face image for model input"""
    face_img = cv2.resize(face_img, (64,64))
    face_input = np.expand_dims(face_img, 0) / 255.0
    return face_input
def class_to_age(age_class_index):
    age_labels = ['0-2','3-6','7-13','14-20','21-27','28-40','41-60','60+']
    return age_labels[age_class_index]
