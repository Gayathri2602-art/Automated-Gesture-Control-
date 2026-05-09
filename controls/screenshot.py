import cv2
import mediapipe as mp
import pyautogui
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

screenshot_timer = 0  # Timer to prevent multiple screenshots in quick succession

while True:
    # Read video frame by frame
    _, frame = cap.read()

    # Flip the image
    frame = cv2.flip( frame, 1)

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

            # Store x, y coordinates of ring finger tip
            x_ring, y_ring = landmarkList[20][1], landmarkList[20][2]

            # Calculate the distance between thumb and ring finger tips
            distance_thumb_ring = math.hypot(x_ring - x_thumb, y_ring - y_thumb)

            # Check if both thumb and ring fingers are close (customize the threshold)
            if distance_thumb_ring < 30:  # Adjust the threshold as needed
                # Prevent multiple screenshots in quick succession (e.g., every 2 seconds)
                if screenshot_timer <= 0:
                    # Capture a screenshot using pyautogui
                    screenshot = pyautogui.screenshot()
                    screenshot.save("screenshot.png")  # Save the screenshot to a file
                    screenshot_timer = 120  # Set a timer to prevent quick successive screenshots (adjust as needed)

    if screenshot_timer > 0:
        screenshot_timer -= 1  # Decrease the screenshot timer

    # Display Video and when 'q' is entered, destroy the window
    cv2.imshow('Image', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
