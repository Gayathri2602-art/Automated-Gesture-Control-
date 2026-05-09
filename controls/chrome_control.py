import cv2
import mediapipe as mp
import subprocess
from math import hypot  # Import the hypot function from the math module

# Initializing the Hand Model
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
    max_num_hands=2
)

Draw = mp.solutions.drawing_utils

# Start capturing video from webcam
cap = cv2.VideoCapture(0)

while True:
    # Read video frame by frame
    _, frame = cap.read()

    # Flip image
    frame = cv2.flip(frame, 1)

    # Convert BGR image to RGB image
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the RGB image
    Process = hands.process(frameRGB)

    landmarkList = []
    # if hands are present in the image(frame)
    if Process.multi_hand_landmarks:
        # detect handmarks
        for handlm in Process.multi_hand_landmarks:
            for _id, landmarks in enumerate(handlm.landmark):
                # store height and width of the image
                height, width, color_channels = frame.shape

                # calculate and append x, y coordinates
                # of handmarks from the image(frame) to lmList
                x, y = int(landmarks.x * width), int(landmarks.y * height)
                landmarkList.append([_id, x, y])

            # draw Landmarks
            Draw.draw_landmarks(frame, handlm, mpHands.HAND_CONNECTIONS)

        # If landmarks list is not empty
        if landmarkList != []:
            # store x, y coordinates of thumb tip
            x_thumb, y_thumb = landmarkList[4][1], landmarkList[4][2]

            # store x, y coordinates of middle finger tip
            x_middle, y_middle = landmarkList[12][1], landmarkList[12][2]

            # calculate the distance between thumb and middle finger tips
            distance_thumb_middle = hypot(x_middle - x_thumb, y_middle - y_thumb)

            # Check if thumb and middle finger are close (gesture for opening Chrome)
            if distance_thumb_middle < 30:
                # Open Google Chrome
                subprocess.Popen(["C:/Program Files/Google/Chrome/Application/chrome.exe"])

    # Display Video and when 'q' is entered, destroy the window
    cv2.imshow('Image', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
