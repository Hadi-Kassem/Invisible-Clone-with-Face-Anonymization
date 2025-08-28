import cv2
import numpy as np
import time
import mediapipe as mp

# --- MediaPipe Face Detection Setup ---
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# --- Open the webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print(" Failed to access the camera.")
    exit()

time.sleep(2)  # let the camera adjust

# --- Capture background (without cloak) ---
print("📸 Capturing background... please stay still")
for _ in range(60):
    ret, bg = cap.read()
    if ret:
        bg = cv2.flip(bg, 1)
print("✅ Background captured")


# --- Helper function to blur faces ---
def blur_faces(frame, face_detection):
    H, W, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(img_rgb)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            x1 = int(max(bbox.xmin * W, 0))
            y1 = int(max(bbox.ymin * H, 0))
            x2 = int(min((bbox.xmin + bbox.width) * W, W))
            y2 = int(min((bbox.ymin + bbox.height) * H, H))
            # Apply blur to face region
            frame[y1:y2, x1:x2] = cv2.blur(frame[y1:y2, x1:x2], (35, 35))
    return frame


# --- Real-time processing loop ---
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror

    # Convert frame to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # --- Cloak color ranges ---
    lower_red1 = np.array([0, 140, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 140, 70])
    upper_red2 = np.array([180, 255, 255])

    # --- Mask for cloak ---
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2

    # Refine mask
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask_inv = cv2.bitwise_not(mask)

    # --- Apply cloak ---
    cloak_area = cv2.bitwise_and(bg, bg, mask=mask)
    non_cloak_area = cv2.bitwise_and(frame, frame, mask=mask_inv)
    frame_with_cloak = cv2.add(cloak_area, non_cloak_area)

    # --- Apply face anonymizer ---
    output_frame = blur_faces(frame_with_cloak, face_detection)

    # Show results
    cv2.imshow("🪄 Invisibility Cloak + Face Blur", output_frame)
    cv2.imshow("🎭 Cloak Mask (debug)", mask)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('b'):  # recapture background
        print("♻ Re-capturing background...")
        for _ in range(60):
            ret, bg = cap.read()
            if ret:
                bg = cv2.flip(bg, 1)
        print("✅ Background updated")

cap.release()
cv2.destroyAllWindows()
face_detection.close()
