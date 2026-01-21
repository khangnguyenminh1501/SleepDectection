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