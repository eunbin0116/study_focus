import cv2
import mediapipe as mp
import numpy as np
from collections import deque

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.22
EYE_CLOSED_FRAMES = 9
NO_FACE_FRAMES = 15

class FocusDetector:
    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.eye_closed_counter = 0
        self.no_face_counter = 0

        # 🔥 추가 (안정화 + 개인화)
        self.state_buffer = deque(maxlen=10)
        self.ear_samples = []
        self.personal_threshold = None

    def smooth_state(self, state):
        self.state_buffer.append(state)
        return max(set(self.state_buffer), key=self.state_buffer.count)

    def _ear(self, landmarks, idx, w, h):
        pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in idx])
        A = np.linalg.norm(pts[1] - pts[5])
        B = np.linalg.norm(pts[2] - pts[4])
        C = np.linalg.norm(pts[0] - pts[3])
        return (A + B) / (2.0 * C)

    def analyze(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            self.no_face_counter += 1
            if self.no_face_counter > NO_FACE_FRAMES:
                return "away", 0, 0, 0
            return "focus", 0, 0, 0

        self.no_face_counter = 0
        lm = results.multi_face_landmarks[0].landmark

        left = self._ear(lm, LEFT_EYE, w, h)
        right = self._ear(lm, RIGHT_EYE, w, h)
        ear = (left + right) / 2

        # 🔥 개인 맞춤 EAR 기준
        if self.personal_threshold is None:
            self.ear_samples.append(ear)
            if len(self.ear_samples) > 30:
                self.personal_threshold = np.mean(self.ear_samples) * 0.7

        threshold = self.personal_threshold if self.personal_threshold else EAR_THRESHOLD

        status = "focus"

        if ear < threshold:
            self.eye_closed_counter += 1
            if self.eye_closed_counter > EYE_CLOSED_FRAMES:
                status = "drowsy"
        else:
            self.eye_closed_counter = 0

        status = self.smooth_state(status)
        return status, 0, ear, 0

    def release(self):
        self.face_mesh.close()