import cv2
import mediapipe as mp
import pyautogui

# Initialize MediaPipe Hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Initialize MediaPipe Drawing module
mp_drawing = mp.solutions.drawing_utils

# Function to check if two points are close
def are_points_close(p1, p2, tolerance=30):
    return abs(p1[0] - p2[0]) < tolerance and abs(p1[1] - p2[1]) < tolerance

# Open your preferred music    player here
    
# Start capturing video from the default camera (0)
cap = cv2.VideoCapture(0)

# Variable to keep track of music state
music_playing = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    # Convert the BGR image to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with MediaPipe Hands
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for landmarks in results.multi_hand_landmarks:
            # Extract landmarks for specific points
            thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

            # Get the position of the tips
            thumb_tip_pos = (int(thumb_tip.x * frame.shape[1]), int(thumb_tip.y * frame.shape[0]))
            index_tip_pos = (int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0]))
            middle_tip_pos = (int(middle_tip.x * frame.shape[1]), int(middle_tip.y * frame.shape[0]))
            ring_tip_pos = (int(ring_tip.x * frame.shape[1]), int(ring_tip.y * frame.shape[0]))
            pinky_tip_pos = (int(pinky_tip.x * frame.shape[1]), int(pinky_tip.y * frame.shape[0]))

            # Draw circles at the tip positions
            cv2.circle(frame, thumb_tip_pos, 10, (0, 0, 255), -1)
            cv2.circle(frame, index_tip_pos, 10, (0, 0, 255), -1)
            cv2.circle(frame, middle_tip_pos, 10, (0, 0, 255), -1)
            cv2.circle(frame, ring_tip_pos, 10, (0, 0, 255), -1)
            cv2.circle(frame, pinky_tip_pos, 10, (0, 0, 255), -1)

            # Check for gestures
            if are_points_close(thumb_tip_pos, index_tip_pos):
                # Perform volume up action (adjust the values as needed)
                pyautogui.press('volumeup')
            elif are_points_close(thumb_tip_pos, middle_tip_pos):
                # Perform volume down action (adjust the values as needed)
                pyautogui.press('volumedown')
            elif are_points_close(thumb_tip_pos, ring_tip_pos):
                # Perform next song action (adjust the values as needed)
                pyautogui.hotkey('ctrl', 'right')
            elif are_points_close(thumb_tip_pos, pinky_tip_pos):
                # Perform previous song action (adjust the values as needed)
                pyautogui.hotkey('ctrl', 'left')

            # Check for gestures
            if are_points_close(thumb_tip_pos, index_tip_pos) and \
               are_points_close(thumb_tip_pos, middle_tip_pos) and \
               are_points_close(thumb_tip_pos, ring_tip_pos) and \
               are_points_close(thumb_tip_pos, pinky_tip_pos):
                # Stop music playback
                if music_playing:
                    pyautogui.press('space')
                    music_playing = False
            elif not (are_points_close(thumb_tip_pos, index_tip_pos) or \
                     are_points_close(thumb_tip_pos, middle_tip_pos) or \
                     are_points_close(thumb_tip_pos, ring_tip_pos) or \
                     are_points_close(thumb_tip_pos, pinky_tip_pos)):
                # Play music
                if not music_playing:
                    pyautogui.press('space')
                    music_playing = True

    # Display the frame
    cv2.imshow('Hand Gesture Control', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close all windows
cap.release()
cv2.destroyAllWindows()