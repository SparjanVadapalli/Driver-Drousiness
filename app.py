# Importing necessary packages
from scipy.spatial import distance as dist
from imutils import face_utils
import numpy as np
import imutils
import dlib
import cv2
import pygame
import time

# SOUND SETUP
pygame.mixer.init()
alarm_sound = pygame.mixer.Sound('alarm.wav')

#EYE FUNCTION
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# MOUTH FUNCTION 
def mouth_aspect_ratio(mou):
    X = dist.euclidean(mou[0], mou[6])
    Y1 = dist.euclidean(mou[2], mou[10])
    Y2 = dist.euclidean(mou[4], mou[8])
    Y = (Y1 + Y2) / 2.0
    return Y / X

yawn_times = []
YAWN_TIME_WINDOW = 30  # seconds
YAWN_ALERT_COUNT = 2

#CAMERA
camera = cv2.VideoCapture(0)

# MODELS
predictor_path = 'shape_predictor_68_face_landmarks.dat'
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

# LANDMARK INDEXES
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

#THRESHOLDS
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 48

MOU_AR_THRESH = 0.75
YAWN_CONSEC_FRAMES = 15

#VARIABLES
eye_counter = 0
yawn_frame_counter = 0
yawns = 0
yawnStatus = False
drowsiness_alert_played = False

# MAIN LOOP
while True:
    ret, frame = camera.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=640)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        mouth = shape[mStart:mEnd]

        ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # Draw contours
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 255), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 255), 1)
        cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (0, 255, 0), 1)

        # EYE DROWSINESS
        if ear < EYE_AR_THRESH:
            eye_counter += 1
            cv2.putText(frame, "Eyes Closed", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if eye_counter >= EYE_AR_CONSEC_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if not drowsiness_alert_played:
                    alarm_sound.play()
                    drowsiness_alert_played = True
        else:
            eye_counter = 0
            drowsiness_alert_played = False
            cv2.putText(frame, "Eyes Open", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # YAWN DETECTION
        if mar > MOU_AR_THRESH:
          yawn_frame_counter += 1

        else:
        # A yawn is counted ONLY if mouth stayed open long enough
            if yawn_frame_counter >= YAWN_CONSEC_FRAMES:

                yawns += 1
                current_time = time.time()
                yawn_times.append(current_time)

                print("Yawn Detected")  # debug (optional)

                # Keep only last 30 seconds yawns
                yawn_times = [t for t in yawn_times if current_time - t <= YAWN_TIME_WINDOW]

                # ALERT CONDITION
                if len(yawn_times) >= YAWN_ALERT_COUNT:
                            cv2.putText(frame, "More Yawning ALERT!", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            if not yawn_alert_played:
                                    cv2.putText(frame, "More Yawning ALERT!", (10, 55),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                    alarm_sound.play()
                                    yawn_alert_played = True

                            # ⭐ RESET after alert
                            yawns = 0
                            yawn_times.clear()

                # reset counter
                yawn_frame_counter = 0
                yawn_alert_played = False

                if yawnStatus:
                        yawns += 1

                        # Store current time
                        current_time = time.time()
                        yawn_times.append(current_time)

                        # Remove yawns older than 30 seconds
                        yawn_times = [t for t in yawn_times if current_time - t <= YAWN_TIME_WINDOW]

                        # Check if yawns exceed threshold
                        if len(yawn_times) > YAWN_ALERT_COUNT:
                                    cv2.putText(frame, "FATIGUE ALERT: Too Many Yawns!", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                                    alarm_sound.play()

                                    yawn_frame_counter = 0
                                    yawnStatus = False


        # DISPLAY STATS
        cv2.putText(frame, f"EAR: {ear:.2f}", (480, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(frame, f"MAR: {mar:.2f}", (480, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(frame, f"Yawns: {yawns}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.putText(frame, "FATIGUE DETECTION SYSTEM", (350, 470),
                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (153, 51, 102), 1)

    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# CLEANUP
cv2.destroyAllWindows()
camera.release()





# # Importing necessary packages
# from scipy.spatial import distance as dist
# from imutils import face_utils
# import numpy as np
# import imutils
# import dlib
# import cv2
# import pygame

# # SOUND SETUP
# pygame.mixer.init()
# alarm_sound = pygame.mixer.Sound('alarm.wav')

# #EYE FUNCTION
# def eye_aspect_ratio(eye):
#     A = dist.euclidean(eye[1], eye[5])
#     B = dist.euclidean(eye[2], eye[4])
#     C = dist.euclidean(eye[0], eye[3])
#     return (A + B) / (2.0 * C)

# # MOUTH FUNCTION 
# def mouth_aspect_ratio(mou):
#     X = dist.euclidean(mou[0], mou[6])
#     Y1 = dist.euclidean(mou[2], mou[10])
#     Y2 = dist.euclidean(mou[4], mou[8])
#     Y = (Y1 + Y2) / 2.0
#     return Y / X

# #CAMERA
# camera = cv2.VideoCapture(0)

# # MODELS
# predictor_path = 'shape_predictor_68_face_landmarks.dat'
# detector = dlib.get_frontal_face_detector()
# predictor = dlib.shape_predictor(predictor_path)

# # LANDMARK INDEXES
# (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
# (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
# (mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# #THRESHOLDS
# EYE_AR_THRESH = 0.25
# EYE_AR_CONSEC_FRAMES = 48

# MOU_AR_THRESH = 0.75
# YAWN_CONSEC_FRAMES = 15

# #VARIABLES
# eye_counter = 0
# yawn_frame_counter = 0
# yawns = 0
# yawnStatus = False
# drowsiness_alert_played = False

# # MAIN LOOP

# while True:
#     ret, frame = camera.read()
#     if not ret:
#         break

#     frame = imutils.resize(frame, width=640)
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#     rects = detector(gray, 0)

#     for rect in rects:
#         shape = predictor(gray, rect)
#         shape = face_utils.shape_to_np(shape)

#         leftEye = shape[lStart:lEnd]
#         rightEye = shape[rStart:rEnd]
#         mouth = shape[mStart:mEnd]

#         ear = (eye_aspect_ratio(leftEye) + eye_aspect_ratio(rightEye)) / 2.0
#         mar = mouth_aspect_ratio(mouth)

#         # Draw contours
#         cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 255), 1)
#         cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 255), 1)
#         cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, (0, 255, 0), 1)

#         # EYE DROWSINESS
#         if ear < EYE_AR_THRESH:
#             eye_counter += 1
#             cv2.putText(frame, "Eyes Closed", (10, 30),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

#             if eye_counter >= EYE_AR_CONSEC_FRAMES:
#                 cv2.putText(frame, "DROWSINESS ALERT!", (10, 55),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

#                 if not drowsiness_alert_played:
#                     alarm_sound.play()
#                     drowsiness_alert_played = True
#         else:
#             eye_counter = 0
#             drowsiness_alert_played = False
#             cv2.putText(frame, "Eyes Open", (10, 30),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

#         # YAWN DETECTION
#         if mar > MOU_AR_THRESH:
#             yawn_frame_counter += 1

#             if yawn_frame_counter >= YAWN_CONSEC_FRAMES:
#                 yawnStatus = True
#                 cv2.putText(frame, "Yawning", (10, 80),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
#         else:
#             if yawnStatus:
#                 yawns += 1  
#             yawn_frame_counter = 0
#             yawnStatus = False

#         # DISPLAY STATS
#         cv2.putText(frame, f"EAR: {ear:.2f}", (480, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

#         cv2.putText(frame, f"MAR: {mar:.2f}", (480, 60),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

#         cv2.putText(frame, f"Yawns: {yawns}", (10, 110),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

#         cv2.putText(frame, "FATIGUE DETECTION SYSTEM", (350, 470),
#                     cv2.FONT_HERSHEY_COMPLEX, 0.6, (153, 51, 102), 1)

#     cv2.imshow("Frame", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # CLEANUP
# cv2.destroyAllWindows()
# camera.release()



