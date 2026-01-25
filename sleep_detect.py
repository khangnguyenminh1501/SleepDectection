# -*- coding: utf-8 -*-

# ======================  CORE / UTILS  ======================

import os, sys, threading
import cv2
import numpy as np
import dlib
import keras
from keras.models import load_model
import face_recognition
from imutils import face_utils
import pygame

# ---------- CONFIG ----------
SCALE = 0.5
ALARM_THRESHOLD = 2

FACIAL_LANDMARKS_PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
EYE_MODEL_PATH = "weights.149-0.01.hdf5"
ALERT_SOUND_PATH = "alert.mp3"

# ---------- pygame init (1 lần) ----------
pygame.mixer.init()

# ---------- Landmark indices ----------
class FacialLandMarksPosition:
    left_eye_start_index, left_eye_end_index = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    right_eye_start_index, right_eye_end_index = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

def predict_eye_state(model, image):
    if image is None or image.size == 0:
        return 1
    try:
        image = cv2.resize(image, (20, 10))
    except cv2.error:
        return 1
    image = image.astype(dtype=np.float32)
    image_batch = np.reshape(image, (1, 10, 20, 1))
    image_batch = keras.applications.mobilenet.preprocess_input(image_batch)
    try:
        prediction = model.predict(image_batch, verbose=0)
        return np.argmax(prediction[0])
    except:
        return 1

def play_alert_sound(alert_sound_enabled: bool):
    if not alert_sound_enabled:
        return
    try:
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.load(ALERT_SOUND_PATH)
            pygame.mixer.music.play()
    except:
        pass

def load_predictor():
    if not os.path.exists(FACIAL_LANDMARKS_PREDICTOR_PATH):
        raise FileNotFoundError(FACIAL_LANDMARKS_PREDICTOR_PATH)
    return dlib.shape_predictor(FACIAL_LANDMARKS_PREDICTOR_PATH)

def load_eye_model():
    if not os.path.exists(EYE_MODEL_PATH):
        raise FileNotFoundError(EYE_MODEL_PATH)

    custom_objects = {'Adagrad': keras.optimizers.Adagrad(learning_rate=0.01)}
    try:
        return load_model(EYE_MODEL_PATH, custom_objects=custom_objects)
    except:
        try:
            m = load_model(EYE_MODEL_PATH, compile=False)
            m.compile(
                optimizer=keras.optimizers.Adagrad(learning_rate=0.01),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            return m
        except:
            return load_model(EYE_MODEL_PATH)
def run_camera_loop(model, predictor):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    countClose = 0
    alert_sound_enabled = True

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        image = frame.copy()
        original_height, original_width = image.shape[:2]
        resized_image = cv2.resize(image, (0, 0), fx=SCALE, fy=SCALE)

        lab = cv2.cvtColor(resized_image, cv2.COLOR_BGR2LAB)
        l, _, _ = cv2.split(lab)
        resized_height, resized_width = l.shape[:2]

        height_ratio = original_height / resized_height
        width_ratio = original_width / resized_width

        face_locations = face_recognition.face_locations(l, model='hog')

        if len(face_locations):
            top, right, bottom, left = face_locations[0]

            x1 = int(left * width_ratio)
            y1 = int(top * height_ratio)
            x2 = int(right * width_ratio)
            y2 = int(bottom * height_ratio)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dlib_rect = dlib.rectangle(x1, y1, x2, y2)

            try:
                shape = predictor(gray, dlib_rect)
                face_landmarks = face_utils.shape_to_np(shape)
            except:
                frame = cv2.flip(frame, 1)
                cv2.imshow('Sleep Detection - Press Q to quit | Press M to toggle sound', frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break
                continue

            left_eye_indices = face_landmarks[
                FacialLandMarksPosition.left_eye_start_index: FacialLandMarksPosition.left_eye_end_index
            ]
            right_eye_indices = face_landmarks[
                FacialLandMarksPosition.right_eye_start_index: FacialLandMarksPosition.right_eye_end_index
            ]

            try:
                (x, y, w, h) = cv2.boundingRect(np.array([left_eye_indices]))
                left_eye = gray[y:y + h, x:x + w]
                left_eye_state = predict_eye_state(model=model, image=left_eye)
            except:
                left_eye_state = 1

            try:
                (x, y, w, h) = cv2.boundingRect(np.array([right_eye_indices]))
                right_eye = gray[y:y + h, x:x + w]
                right_eye_state = predict_eye_state(model=model, image=right_eye)
            except:
                right_eye_state = 1

            left_eye_open = (left_eye_state == 1)
            right_eye_open = (right_eye_state == 1)

            if (not left_eye_open) and (not right_eye_open):
                countClose += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            else:
                countClose = 0
                if left_eye_open and right_eye_open:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        else:
            countClose = 0

        frame = cv2.flip(frame, 1)

        if countClose > ALARM_THRESHOLD:
            cv2.putText(frame, "BUON NGU! CANH BAO!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            threading.Thread(target=play_alert_sound, args=(alert_sound_enabled,), daemon=True).start()

        sound_status = "Sound: ON" if alert_sound_enabled else "Sound: OFF"
        cv2.putText(frame, sound_status, (10, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow('Sleep Detection - Press Q to quit | Press M to toggle sound', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            alert_sound_enabled = not alert_sound_enabled

    cap.release()
    cv2.destroyAllWindows()

def main():
    predictor = load_predictor()
    model = load_eye_model()
    run_camera_loop(model=model, predictor=predictor)

if __name__ == "__main__":
    main()