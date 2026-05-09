import sys
import cv2
import mediapipe
import numpy as np
import pyautogui
import pydirectinput as p1
import imutils

cap = cv2.VideoCapture(0)  # Use index 0 for the first camera

if not cap.isOpened():  # Check if the camera is opened successfully
    print("Error: Failed to open camera.")
    sys.exit()

initHand = mediapipe.solutions.hands
mainHand = initHand.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8)
draw = mediapipe.solutions.drawing_utils
screen_width, screen_height = pyautogui.size()
pX, pY = 0, 0
cX, cY = 0, 0

def hand_landmarks(img, color_img):
    landmark_list = []
    landmark_positions = mainHand.process(color_img)
    landmark_check = landmark_positions.multi_hand_landmarks
    if landmark_check:
        for hand in landmark_check:
            for index, landmark in enumerate(hand.landmark):
                draw.draw_landmarks(img, hand, initHand.HAND_CONNECTIONS)
                h, w, c = img.shape
                centerX, centerY = int(landmark.x * w), int(landmark.y * h)
                landmark_list.append([index, centerX, centerY])
    return landmark_list

def fingers(landmarks):
    finger_tips = []
    tip_ids = [4, 8, 12, 16, 20]
    if landmarks[tip_ids[0]][1] > landmarks[tip_ids[0] - 1][1]:
        finger_tips.append(1)
    else:
        finger_tips.append(0)
    for id in range(1, 5):
        if landmarks[tip_ids[id]][2] < landmarks[tip_ids[id] - 3][2]:
            finger_tips.append(1)
        else:
            finger_tips.append(0)
    return finger_tips

while True:
    ret, frame = cap.read()
    if not ret:  # Check if frame retrieval was successful
        print("Error: Couldn't retrieve frame from the camera.")
        break
    
    frame = imutils.resize(frame, width=800)  # Resize the frame for better display

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    lm_list = hand_landmarks(frame, img_rgb)

    if len(lm_list) != 0:
        x1, y1 = lm_list[8][1:]
        x2, y2 = lm_list[12][1:]
        finger = fingers(lm_list)

        if finger[1] == 1 and finger[2] == 0 and finger[4] == 0:
            x3 = np.interp(x1, (75, 640 - 75), (0, screen_width))
            y3 = np.interp(y1, (75, 480 - 75), (0, screen_height))

            cX = pX + (x3 - pX) / 7
            cY = pY + (y3 - pY) / 7

            pyautogui.moveTo(screen_width - cX, cY)
            pX, pY = cX, cY

        if finger[1] == 0 and finger[0] == 1:
             p1.click(button='left')

        if sum(finger) == 5:
             p1.keyDown("right")
             p1.keyUp("left")

        elif sum(finger) == 0:
             p1.keyDown("left")
             p1.keyUp("right")

        elif finger[1] == 1 and finger[2] == 1 and finger[3] == 1:
             p1.press("space")

        elif finger[1] == 1:
             p1.keyUp("right")
             p1.keyUp("left")

    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()