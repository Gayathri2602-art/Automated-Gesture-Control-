import cv2
import mediapipe as mp
import pyautogui

# Initialize video capture
cap = cv2.VideoCapture(0)

Draw = mp.solutions.drawing_utils
# Initialize Hand detection
hand_detector = mp.solutions.hands.Hands()
drawing_utils = mp.solutions.drawing_utils

# Get the screen size
screen_width, screen_height = pyautogui.size()

# Initialize cursor position variables
cursor_x = 0
cursor_y = 0

index_x = 0  # Initialize index_x
index_y = 0  # Initialize index_y

while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame for hand detection
    output = hand_detector.process(rgb_frame)
    hands = output.multi_hand_landmarks

    if hands:
        for hand in hands:
            drawing_utils.draw_landmarks(frame, hand)
            landmarks = hand.landmark
            for id, landmark in enumerate(landmarks):
                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)

                if id == 8:
                    # Draw a circle at the tip of the index finger
                    cv2.circle(img=frame, center=(x, y), radius=10, color=(0, 255, 255))
                    index_x = int(screen_width / frame_width * x)
                    index_y = int(screen_height / frame_height * y)

                if id == 4:
                    # Draw a circle at the tip of the thumb
                    cv2.circle(img=frame, center=(x, y), radius=10, color=(0, 255, 255))
                    thumb_x = int(screen_width / frame_width * x)
                    thumb_y = int(screen_height / frame_height * y)

                    # Calculate the distance between index finger and thumb tip
                    distance = ((index_x - thumb_x) ** 2 + (index_y - thumb_y) ** 2) ** 0.5

                    # Define a threshold for clicking and moving the cursor
                    click_threshold = 20
                    move_threshold = 100

                    if distance < click_threshold:
                        # Click the mouse when fingers are close
                        pyautogui.click()
                        pyautogui.sleep(1)
                    elif distance < move_threshold:
                        # Move the mouse cursor when fingers are somewhat close
                        pyautogui.moveTo(index_x, index_y)

    cv2.imshow('Virtual Mouse', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release video capture and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
