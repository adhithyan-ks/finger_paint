
import cv2
import mediapipe as mp
import numpy as np
import base64
import threading

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Shared drawing state
lock = threading.Lock()
draw_color = (255, 0, 255)
brush_size = 8
canvas = None

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.55
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/process_frame", methods=["POST"])
def process_frame():
    global canvas

    data = request.get_json(silent=True)

    if not data or "image" not in data:
        return jsonify({"error": "No frame received"}), 400

    try:
        image_data = data["image"].split(",", 1)[-1]
        decoded = base64.b64decode(image_data)

        frame = cv2.imdecode(
            np.frombuffer(decoded, np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({"error": "Invalid frame"}), 400

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        with lock:

            if canvas is None or canvas.shape != frame.shape:
                canvas = np.zeros_like(frame)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:

                hand = result.multi_hand_landmarks[0]
                points = hand.landmark

                ix = int(points[8].x * width)
                iy = int(points[8].y * height)

                index_up = points[8].y < points[6].y
                middle_up = points[12].y < points[10].y

                # Paint with index finger only
                if index_up and not middle_up:
                    cv2.circle(
                        canvas,
                        (ix, iy),
                        brush_size,
                        draw_color,
                        -1
                    )

                cv2.circle(
                    frame,
                    (ix, iy),
                    12,
                    (255, 255, 255),
                    2
                )

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

            combined = cv2.addWeighted(
                frame, 1.0,
                canvas, 0.75,
                0
            )

        success, buffer = cv2.imencode(
            ".jpg",
            combined,
            [cv2.IMWRITE_JPEG_QUALITY, 75]
        )

        if not success:
            return jsonify({"error": "Encoding failed"}), 500

        encoded = base64.b64encode(
            buffer.tobytes()
        ).decode("utf-8")

        return jsonify({
            "image": "data:image/jpeg;base64," + encoded
        })

    except Exception:
        app.logger.exception("Frame processing error")
        return jsonify({"error": "Frame processing failed"}), 500


@app.route("/set_color", methods=["POST"])
def set_color():
    global draw_color

    data = request.get_json(silent=True) or {}
    color = data.get("color", "#ff00ff").lstrip("#")

    if len(color) != 6:
        return jsonify({"error": "Invalid color"}), 400

    try:
        r, g, b = (
            int(color[i:i+2], 16)
            for i in (0, 2, 4)
        )
    except ValueError:
        return jsonify({"error": "Invalid color"}), 400

    with lock:
        draw_color = (b, g, r)

    return jsonify({"ok": True})


@app.route("/set_brush", methods=["POST"])
def set_brush():
    global brush_size

    data = request.get_json(silent=True) or {}

    with lock:
        brush_size = max(
            2,
            min(30, int(data.get("size", 8)))
        )

    return jsonify({"ok": True})


@app.route("/clear", methods=["POST"])
def clear():
    global canvas

    with lock:
        if canvas is not None:
            canvas[:] = 0

    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
