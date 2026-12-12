# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 18:54:54 2026

@author: jolen
"""

import cv2
from ultralytics import YOLO

# Load custom-trained olive detection model
model = YOLO("olive_model.pt")
print("Model classes:", model.names)

# Open laptop webcam
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Could not open laptop webcam!")

try:
    window_name = "Olive Recognition Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)

    while True:
        success, frame = cap.read()

        if not success:
            print("Camera read error!")
            break

        # Run YOLO detection
        results = model(frame, conf=0.40, verbose=False)

        olive_detected = False

        for result in results:
            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                if class_name.lower() == "olive-detector":

                    olive_detected = True

                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0]
                    )

                    # Draw bounding box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Olive: {confidence:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

        # Display detection status
        status = (
            "OLIVE DETECTED!"
            if olive_detected
            else "NO OLIVE DETECTED"
        )

        cv2.putText(
            frame,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if olive_detected else (0, 0, 255),
            2
        )

        cv2.imshow(window_name, frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
