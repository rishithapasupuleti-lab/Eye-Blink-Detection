import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import time

# ----------- FUNCTION: Eye Aspect Ratio -----------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ----------- CONSTANTS -----------
EAR_THRESHOLD = 0.25
COUNTER = 0
TOTAL_BLINKS = 0

# ----------- LOAD MODELS -----------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Eye landmark indexes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# ----------- START CAMERA -----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2)  # Camera warm-up

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        continue

    # Improve display
    frame = cv2.resize(frame, (640, 480))
    frame = cv2.flip(frame, 1)
    frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=30)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)

    for face in faces:
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        # Draw eye points
        for (x, y) in leftEye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
        for (x, y) in rightEye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # ----------- BLINK DETECTION -----------
        if ear < EAR_THRESHOLD:
            COUNTER += 1
            cv2.putText(frame, "Eyes Closed", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            if COUNTER >= 3:
                TOTAL_BLINKS += 1
                print("Blink Detected")
            COUNTER = 0

        # Show EAR value
        cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show Blink Count
        cv2.putText(frame, f"Blinks: {TOTAL_BLINKS}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (225, 255, 0), 2)

    cv2.imshow("Eye Blink Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()