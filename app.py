import cv2
import mediapipe as mp
import numpy as np
import threading
from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__)

# Shared game state
state_lock = threading.Lock()
draw_color = (255, 0, 255)  # BGR: magenta
brush_size = 8
canvas = None
camera = None
hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.55,
)
mp_draw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    return camera


def generate_frames():
    global canvas
    cap = get_camera()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        if canvas is None or canvas.shape[:2] != (height, width):
            canvas = np.zeros((height, width, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            points = hand_landmarks.landmark

            # Index fingertip (8), index PIP (6), middle fingertip (12), middle PIP (10)
            ix, iy = int(points[8].x * width), int(points[8].y * height)
            index_up = points[8].y < points[6].y
            middle_up = points[12].y < points[10].y

            # Draw only when index is raised and middle finger is lowered.
            if index_up and not middle_up:
                with state_lock:
                    cv2.circle(canvas, (ix, iy), brush_size, draw_color, -1)

            # Small cursor ring at the index fingertip
            cv2.circle(frame, (ix, iy), 14, (255, 255, 255), 2)
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Combine camera image and transparent painting layer
        combined = cv2.addWeighted(frame, 1.0, canvas, 0.75, 0)
        cv2.putText(combined, "Raise INDEX finger to paint | Keep MIDDLE finger down",
                    (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        ok, buffer = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.post("/set_color")
def set_color():
    global draw_color
    data = request.get_json(silent=True) or {}
    color = data.get("color", "#ff00ff").lstrip("#")
    if len(color) != 6:
        return jsonify({"ok": False, "error": "Invalid color"}), 400
    try:
        r, g, b = (int(color[i:i+2], 16) for i in (0, 2, 4))
    except ValueError:
        return jsonify({"ok": False, "error": "Invalid color"}), 400
    with state_lock:
        draw_color = (b, g, r)
    return jsonify({"ok": True})


@app.post("/set_brush")
def set_brush():
    global brush_size
    data = request.get_json(silent=True) or {}
    size = max(2, min(30, int(data.get("size", 8))))
    with state_lock:
        brush_size = size
    return jsonify({"ok": True, "size": size})


@app.post("/clear")
def clear():
    global canvas
    with state_lock:
        if canvas is not None:
            canvas[:] = 0
    return jsonify({"ok": True})


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)
