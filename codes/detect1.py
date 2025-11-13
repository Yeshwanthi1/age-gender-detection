import cv2
import numpy as np
from tensorflow.keras.models import load_model
from utils import detect_faces, preprocess_face, class_to_age

gender_labels = ['Male', 'Female']  # 0 → Male, 1 → Female
age_model = load_model('../models/age_model.h5')
gender_model = load_model('../models/gender_model.h5')
print("-----Choose input------", "1 = Upload Image", "2 = Webcam",sep="\n")
choice = input("Enter 1 or 2: ")
if choice == '1':
    import tkinter as tk
    from tkinter.filedialog import askopenfilename
    root = tk.Tk()
    root.withdraw()
    file_path = askopenfilename()
    img = cv2.imread(file_path)
else:
    cap = cv2.VideoCapture(0)
    img = None
screen_res = 1280, 720  # Set your screen resolution here
while True:
    if choice == '2':
        ret, img = cap.read()
        if not ret:
            break
    scale_width = screen_res[0] / img.shape[1]
    scale_height = screen_res[1] / img.shape[0]
    scale = min(scale_width, scale_height)
    window_width = int(img.shape[1] * scale)
    window_height = int(img.shape[0] * scale)
    resized_img = cv2.resize(img, (window_width, window_height))
    canvas = np.zeros((screen_res[1], screen_res[0], 3), dtype=np.uint8)
    x_offset = (screen_res[0] - window_width) // 2
    y_offset = (screen_res[1] - window_height) // 2
    canvas[y_offset:y_offset+window_height,x_offset:x_offset+window_width]=resized_img
    faces = detect_faces(resized_img)
    for (x, y, w, h) in faces:
        face_img = resized_img[y:y+h, x:x+w]
        face_input = preprocess_face(face_img)
        age_pred_index = np.argmax(age_model.predict(face_input))
        age_label = class_to_age(age_pred_index)
        pred = gender_model.predict(face_input)
        gender_index = np.argmax(pred)
        gender_label = gender_labels[gender_index]
        x_canvas = x + x_offset
        y_canvas = y + y_offset
        cv2.rectangle(canvas, (x_canvas, y_canvas), 
                      (x_canvas+w, y_canvas+h), (0, 255, 0), 2)
        cv2.putText(canvas, f"{age_label}", (x_canvas, y_canvas+h+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(canvas, f"{gender_label}", (x_canvas, y_canvas+h+45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.imshow("Age & Gender Detection", canvas)
    if choice == '1':
        cv2.waitKey(0)
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
if choice == '2':
    cap.release()
print(len(train_images_folder))
cv2.destroyAllWindows()





