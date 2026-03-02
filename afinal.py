import os
import cv2
import mediapipe as mp
import numpy as np
import time
import requests
from PIL import Image
import google.generativeai as genai

# ------------------ API SETUP ------------------
API_KEY = "AIzaSyBAJ3mRyChDPxvCGv1QqeQ1exo4-UzAaAY"

if not API_KEY:
    print("❌ Please set GEMINI_API_KEY environment variable.")
    exit()

genai.configure(api_key=API_KEY)
MODEL_NAME = "gemini-1.5-flash"

# ------------------ INITIALIZATION ------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

prev_x, prev_y = None, None
draw_ready_time = None
submit_time = None

DRAW_DELAY = 1.0
SUBMIT_DELAY = 1.5
ERASER_RADIUS = 30

# ------------------ AI FUNCTION ------------------

def process_and_generate(sketch_canvas):
    try:
        cv2.imshow("AI Input - Sketch", sketch_canvas)
        cv2.waitKey(1)

        print("\n[1/2] Gemini analyzing sketch...")

        rgb_canvas = cv2.cvtColor(sketch_canvas, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_canvas)

        prompt = (
            "Describe this black and white sketch in one detailed sentence "
            "for realistic AI image generation."
        )

        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(
        [prompt, pil_img]
        )


        refined_description = response.text.strip()
        print("Generated Prompt:", refined_description)

        print("[2/2] Generating realistic image...")

        encoded_prompt = requests.utils.quote(refined_description)

        image_url = (
            f"https://image.pollinations.ai/prompt/{encoded_prompt}"
            "?width=1024&height=1024&model=flux&nologo=true"
        )

        img_res = requests.get(image_url, timeout=60)

        if img_res.status_code == 200:
            arr = np.frombuffer(img_res.content, np.uint8)
            final_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

            cv2.imshow("AI Generated Output", cv2.resize(final_img, (600, 600)))
            print("✅ Transformation Complete!")
        else:
            print("❌ Failed to generate image.")

    except Exception as e:
        print("AI Processing Error:", e)

# ------------------ MAIN LOOP ------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    cv2.rectangle(frame, (0, 0), (w, 45), (20, 20, 20), -1)
    cv2.putText(
        frame,
        "Index: Draw | 3 Fingers: Erase | Fist: Submit",
        (10, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            index_tip = hand_landmarks.landmark[8]
            ix, iy = int(index_tip.x * w), int(index_tip.y * h)

            tips = [8, 12, 16, 20]
            fingers = [
                hand_landmarks.landmark[tip].y <
                hand_landmarks.landmark[tip - 2].y
                for tip in tips
            ]

            # FIST = SUBMIT
            if not any(fingers):
                draw_ready_time = None
                prev_x, prev_y = None, None

                if submit_time is None:
                    submit_time = time.time()
                elif time.time() - submit_time >= SUBMIT_DELAY:
                    if np.any(canvas):
                        process_and_generate(canvas.copy())
                        canvas[:] = 0
                    submit_time = None

            # 3 FINGERS = ERASE
            elif fingers[0] and fingers[1]:
                submit_time = None
                draw_ready_time = None
                prev_x, prev_y = None, None
                cv2.circle(canvas, (ix, iy), ERASER_RADIUS, (0, 0, 0), -1)

            # INDEX ONLY = DRAW
            elif fingers[0] and not any(fingers[1:]):
                submit_time = None

                if draw_ready_time is None:
                    draw_ready_time = time.time()

                elapsed = time.time() - draw_ready_time

                if elapsed >= DRAW_DELAY:
                    if prev_x is not None:
                        cv2.line(
                            canvas,
                            (prev_x, prev_y),
                            (ix, iy),
                            (255, 255, 255),
                            5
                        )
                    prev_x, prev_y = ix, iy

            else:
                draw_ready_time = None
                submit_time = None
                prev_x, prev_y = None, None
    else:
        draw_ready_time = None
        submit_time = None
        prev_x, prev_y = None, None

    overlay = cv2.addWeighted(frame, 0.7, canvas, 1.0, 0)
    cv2.imshow("GestureSketch AI", overlay)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()