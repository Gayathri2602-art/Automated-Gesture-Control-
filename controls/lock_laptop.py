import cv2
import mediapipe as mp
import pyautogui
import ctypes
import math

# Initialize the Hand Model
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

lock_timer = 0  # Timer to prevent multiple locks in quick succession

while True:
    # Read video frame by frame
    _, frame = cap.read()

    # Flip the image
    frame = cv2.flip(frame, 1)

    # Convert BGR image to RGB image
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the RGB image
    Process = hands.process(frameRGB)

    landmarkList = []
    # If hands are present in the image(frame)
    if Process.multi_hand_landmarks:
        # Detect handmarks
        for handlm in Process.multi_hand_landmarks:
            for _id, landmarks in enumerate(handlm.landmark):
                # Store height and width of the image
                height, width, color_channels = frame.shape

                # Calculate and append x, y coordinates
                # of handmarks from the image(frame) to lmList
                x, y = int(landmarks.x * width), int(landmarks.y * height)
                landmarkList.append([_id, x, y])

            # Draw Landmarks
            Draw.draw_landmarks(frame, handlm, mpHands.HAND_CONNECTIONS)

        # If landmarks list is not empty
        if landmarkList != []:
            # Store x, y coordinates of thumb tip
            x_thumb, y_thumb = landmarkList[4][1], landmarkList[4][2]

            # Store x, y coordinates of index finger tip
            x_index, y_index = landmarkList[8][1], landmarkList[8][2]

            # Calculate the distance between thumb and index finger tips
            distance_thumb_index = math.hypot(x_index - x_thumb, y_index - y_thumb)

            # Check if both thumb and index fingers are open (customize the threshold)
            if distance_thumb_index > 50:  # Adjust the threshold as needed
                # Prevent multiple locks in quick succession (e.g., every 2 seconds)
                if lock_timer <= 0:
                    # Simulate pressing the Windows+L keys to lock the computer
                    pyautogui.hotkey("winleft", "l")
                    lock_timer = 120  # Set a timer to prevent quick successive locks (adjust as needed)

    if lock_timer > 0:
        lock_timer -= 1  # Decrease the lock timer

    # Display Video and when 'q' is entered, destroy the window
    cv2.imshow('Image', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
