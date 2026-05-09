import cv2
import mediapipe as mp
import pyautogui
from math import hypot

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
    index_finger_tip = None

    # If hands are present in the image(frame)
    if Process.multi_hand_landmarks:
        # Detect handmarks
        for handlm in Process.multi_hand_landmarks:
            for _id, landmarks in enumerate(handlm.landmark):
                # Store height and width of the image
                height, width, color_channels = frame.shape

                # Calculate and append x, y coordinates of handmarks from the image(frame) to lmList
                x, y = int(landmarks.x * width), int(landmarks.y * height)
                landmarkList.append([_id, x, y])

            # Draw Landmarks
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
