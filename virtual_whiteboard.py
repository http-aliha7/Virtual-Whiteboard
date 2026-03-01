import cv2
import numpy as np
import mediapipe as mp
from vosk import Model, KaldiRecognizer
import pyaudio
import json  # Required for parsing Vosk result

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Canvas
canvas = np.zeros((720, 1280, 3), np.uint8)

# Colors (added "red" for voice command)
colors = {
    "white": (255, 255, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "pink": (255, 0, 255),
    "red": (0, 0, 255),      # Added for voice
    "eraser": (0, 0, 0),
    "pointer": (0, 255, 255)
}
current_color = colors["pink"]
brush_thickness = 7
eraser_thickness = 40

# Drawing state
xp, yp = 0, 0
drawing = False

# Shape mode states
shape_mode = None           # "line", "circle", "rect", None
start_x, start_y = 0, 0
shape_points = []           # for circle/rect

# Shake detection
wrist_history = []          # list of (frame_count, wrist_x)
MAX_HISTORY = 10
SHAKE_THRESHOLD = 120       # pixels of total left-right movement

# Initialize finger tracking variable
previous_fingers_up = 0

def fingers_up(hand_landmarks):
    """
    Returns [thumb, index, middle, ring, pinky]
    1 = finger up, 0 = finger down
    """
    tips_ids = [4, 8, 12, 16, 20]
    fingers = []
    lm = hand_landmarks.landmark
    # Thumb (x-axis comparison)
    if lm[tips_ids[0]].x < lm[tips_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    # Other fingers (y-axis comparison)
    for id in range(1, 5):
        if lm[tips_ids[id]].y < lm[tips_ids[id] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

# Vosk setup - CHANGE THIS PATH to your actual unzipped model folder
model_path = r"C:\Users\My Pc\Downloads\vosk-model-small-en-us-0.15\vosk-model-small-en-us-0.15"
try:
    model = Model(model_path)
    recognizer = KaldiRecognizer(model, 16000)
except Exception as e:
    print("Vosk model failed to load:", e)
    recognizer = None  # fallback - voice won't work but app continues

# Microphone setup
mic = pyaudio.PyAudio()
stream = mic.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8000)
stream.start_stream()

while True:
    success, frame = cap.read()
    if not success:
        break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Header
    header = np.zeros((100, w, 3), np.uint8)
    cv2.rectangle(header, (0, 0), (150, 100), (255, 255, 255), -1)
    cv2.rectangle(header, (150, 0), (300, 100), (255, 0, 0), -1)
    cv2.rectangle(header, (300, 0), (450, 100), (0, 255, 0), -1)
    cv2.rectangle(header, (450, 0), (600, 100), (255, 0, 255), -1)
    cv2.rectangle(header, (600, 0), (800, 100), (50, 50, 50), -1)
    cv2.putText(header, "Eraser", (630, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    frame[0:100, 0:w] = header

    # ================== VOICE COMMAND LISTENING ==================
    if recognizer is not None:
        try:
            data = stream.read(4000, exception_on_overflow=False)
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").lower().strip()
                if text:
                    print("Heard:", text)
                    feedback_text = ""
                    if "clear" in text or "erase all" in text or "clear canvas" in text:
                        canvas = np.zeros((720, 1280, 3), np.uint8)
                        feedback_text = "Canvas Cleared by Voice!"
                    elif "circle" in text or "draw circle" in text:
                        cx, cy = 640, 360  # center; you can make dynamic later
                        cv2.circle(canvas, (cx, cy), 120, current_color, brush_thickness)
                        feedback_text = "Circle Drawn by Voice!"
                    elif "rectangle" in text or "draw rectangle" in text:
                        # Draw a rectangle at fixed position (left-top to right-bottom)
                        cv2.rectangle(canvas, (300, 200), (980, 520), current_color, brush_thickness)
                        feedback_text = "Rectangle Drawn by Voice!"
                    elif "line" in text or "draw line" in text:
                        cv2.line(canvas, (200, 360), (1080, 360), current_color, brush_thickness)
                        feedback_text = "Line Drawn by Voice!"
                    elif "red" in text:
                        current_color = colors["red"]
                        feedback_text = "Red Color Selected by Voice!"
                    elif "blue" in text:
                        current_color = colors["blue"]
                        feedback_text = "Blue Color Selected by Voice!"
                    elif "green" in text:
                        current_color = colors["green"]
                        feedback_text = "Green Color Selected by Voice!"

                    if feedback_text:
                        cv2.putText(frame, feedback_text, (200, 400),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        except Exception as e:
            print("Voice processing error:", e)

    # ================== HAND DETECTION & GESTURES ==================
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    current_fingers_up = 0
    index_tip = (0, 0)
    wrist_x = None
    finger_state = [0, 0, 0, 0, 0]  # default fallback

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(handLms.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            if wrist_x is None and len(lm_list) > 0:
                wrist_x = lm_list[0][1]

            finger_state = fingers_up(handLms)
            current_fingers_up = sum(finger_state)

            if len(lm_list) > 8:
                index_tip = lm_list[8][1], lm_list[8][2]

    if wrist_x is not None:
        wrist_history.append((cv2.getTickCount(), wrist_x))
        if len(wrist_history) > MAX_HISTORY:
            wrist_history.pop(0)

    # Shake to clear
    if current_fingers_up == 5 and len(wrist_history) >= 8:
        xs = [pos for _, pos in wrist_history]
        total_move = max(xs) - min(xs)
        if total_move > SHAKE_THRESHOLD:
            canvas = np.zeros((720, 1280, 3), np.uint8)
            cv2.putText(frame, "Canvas Cleared!", (400, 360),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
            wrist_history.clear()
            cv2.waitKey(600)

    # Shape / Mode switching
    fingers_changed = (current_fingers_up != previous_fingers_up)

    if current_fingers_up == 2 and finger_state[1] and finger_state[2]:
        shape_mode = "line"
        if fingers_changed and not drawing:
            start_x, start_y = index_tip
            drawing = True
    elif current_fingers_up == 3 and finger_state[1] and finger_state[2] and finger_state[3]:
        shape_mode = "circle"
        if fingers_changed and not drawing:
            shape_points = []
            drawing = True
    elif current_fingers_up == 4 and finger_state[1] and finger_state[2] and finger_state[3] and finger_state[4]:
        shape_mode = "rect"
        if fingers_changed and not drawing:
            shape_points = []
            drawing = True
    else:
        if drawing and fingers_changed:
            if shape_mode == "line" and start_x and start_y:
                cv2.line(canvas, (start_x, start_y), index_tip, current_color, brush_thickness)
            elif shape_mode == "circle" and len(shape_points) >= 2:
                cx = int(np.mean([p[0] for p in shape_points]))
                cy = int(np.mean([p[1] for p in shape_points]))
                r = 0
                for p in shape_points:
                    r += np.hypot(p[0] - cx, p[1] - cy)
                r = int(r / len(shape_points)) + 10
                cv2.circle(canvas, (cx, cy), r, current_color, brush_thickness)
            elif shape_mode == "rect" and len(shape_points) >= 2:
                xs = [p[0] for p in shape_points]
                ys = [p[1] for p in shape_points]
                cv2.rectangle(canvas, (min(xs), min(ys)), (max(xs), max(ys)), current_color, brush_thickness)
            drawing = False
            shape_mode = None
            start_x, start_y = 0, 0
            shape_points = []

    if drawing and shape_mode in ["circle", "rect"] and index_tip != (0, 0):
        shape_points.append(index_tip)

    # Free drawing
    if current_fingers_up == 1 and finger_state[1] == 1:
        cv2.circle(frame, index_tip, 10, current_color, -1)
        if xp == 0 and yp == 0:
            xp, yp = index_tip
        thickness = eraser_thickness if current_color == colors["eraser"] else brush_thickness
        cv2.line(canvas, (xp, yp), index_tip, current_color, thickness)
        xp, yp = index_tip
    else:
        xp, yp = 0, 0

    # Color selection
    if current_fingers_up == 2 and finger_state[1] and finger_state[2]:
        ix, iy = index_tip
        cv2.circle(frame, (ix, iy), 10, (0, 255, 255), -1)
        if iy < 100:
            if 0 < ix < 150:
                current_color = colors["white"]
            elif 150 < ix < 300:
                current_color = colors["blue"]
            elif 300 < ix < 450:
                current_color = colors["green"]
            elif 450 < ix < 600:
                current_color = colors["pink"]
            elif 600 < ix < 800:
                current_color = colors["eraser"]

    # Pointer mode
    if current_fingers_up == 3 and finger_state[1] and finger_state[2] and finger_state[3]:
        xp, yp = 0, 0
        cv2.circle(frame, index_tip, 20, colors["pointer"], 3)
        cv2.putText(frame, "POINTER MODE", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors["pointer"], 2)

    previous_fingers_up = current_fingers_up

    # Merge & show
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)
    cv2.imshow("Virtual Whiteboard - Voice + Gestures", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
stream.stop_stream()
stream.close()
mic.terminate()
cap.release()
cv2.destroyAllWindows()