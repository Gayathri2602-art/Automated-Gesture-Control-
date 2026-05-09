import cv2
import mediapipe as mp
import pyautogui
from math import hypot
import screen_brightness_control as sbc
import numpy as np
import subprocess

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

# Start capturing video from the webcam
cap = cv2.VideoCapture(0)

# Initialize some variables for scrolling
scrolling = False
scroll_start_y = 0

# Initialize some variables for brightness control
brightness_increase = False
brightness_decrease = False
brightness_level = 50  # Default brightness level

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
    thumb_tip = None
    index_finger_tip = None
    ring_finger_tip = None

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

            # Get the position of the thumb tip (Landmark 4), index finger tip (Landmark 8), and ring finger tip (Landmark 12)
            if len(landmarkList) > 12:
                thumb_tip = landmarkList[4][1], landmarkList[4][2]
                index_finger_tip = landmarkList[8][1], landmarkList[8][2]
                little_finger_tip = landmarkList[20][1], landmarkList[20][2]
                thumb_finger_tip = landmarkList[4][1], landmarkList[4][2]

            # Draw Landmarks
            Draw.draw_landmarks(frame, handlm, mpHands.HAND_CONNECTIONS)

        # Check if thumb and index finger are close (gesture for increasing brightness)
        if thumb_tip and index_finger_tip:
            distance_thumb_index = hypot(index_finger_tip[0] - thumb_tip[0], index_finger_tip[1] - thumb_tip[1])
            if distance_thumb_index < 30:
                brightness_increase = True
                brightness_decrease = False

        # Check if thumb and ring finger are close (gesture for decreasing brightness)
        if thumb_tip and ring_finger_tip:
            distance_thumb_little = hypot(little_finger_tip[0] - thumb_finger_tip[0], little_finger_tip[1] - thumb_finger_tip[1])
            if distance_thumb_little < 30:
                brightness_increase = False
                brightness_decrease = True

        # Adjust brightness level based on gestures
        if brightness_increase:
            brightness_level += 5  # Increase brightness by 5 units
        elif brightness_decrease:
            brightness_level -= 5  # Decrease brightness by 5 units

        # Clip brightness level to a valid range (0 to 100)
        brightness_level = max(0, min(brightness_level, 100))

        # Set brightness
        sbc.set_brightness(brightness_level)
        
        x_thumb, y_thumb = landmarkList[4][1], landmarkList[4][2]

            # store x, y coordinates of middle finger tip
        x_middle, y_middle = landmarkList[12][1], landmarkList[12][2]

            # calculate the distance between thumb and middle finger tips
        distance_thumb_middle = hypot(x_middle - x_thumb, y_middle - y_thumb)

            # Check if thumb and middle finger are close (gesture for opening Chrome)
        if distance_thumb_middle < 30:
                # Open Google Chrome
            subprocess.Popen(["C:/Program Files/Google/Chrome/Application/chrome.exe"])
        
        Draw.draw_landmarks(frame, handlm, mpHands.HAND_CONNECTIONS)

            # Get the position of the index finger tip (Landmark 8)
        if len(landmarkList) > 8:
                index_finger_tip = landmarkList[8][1], landmarkList[8][2]

        # If landmarks list is not empty
        if landmarkList != [] and index_finger_tip:
            # Draw a red circle for the index finger tip
            cv2.circle(frame, index_finger_tip, 10, (0, 0, 255), cv2.FILLED)

            # If scrolling is not in progress, check if the index finger is close to the thumb (gesture to start scrolling)
            if not scrolling:
                x_thumb, y_thumb = landmarkList[4][1], landmarkList[4][2]
                distance_thumb_index = hypot(index_finger_tip[0] - x_thumb, index_finger_tip[1] - y_thumb)
                if distance_thumb_index < 30:
                    scrolling = True
                    scroll_start_y = index_finger_tip[1]

            # If scrolling is in progress, calculate the scroll amount based on finger movement
            if scrolling:
                scroll_amount = index_finger_tip[1] - scroll_start_y
                # Adjust the scroll sensitivity as needed
                scroll_sensitivity = 2
                # Perform scrolling using the pyautogui library
                pyautogui.scroll(scroll_amount * scroll_sensitivity)

    # Display Video and when 'q' is entered, destroy the window
    cv2.imshow('Image', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
