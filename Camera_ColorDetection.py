"""
Laura Phan
12-02-2026

Dofbot Bartender Project

Color Recognition Testing Using Laptop Webcam
Detects red, green, blue, and yellow cups
using HSV color segmentation.
"""

import cv2
import numpy as np

# Connect to camera
cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# HSV ranges for each color
color_ranges = {
    "red": [
        (np.array([0, 100, 100]), np.array([10, 255, 255])),
        (np.array([170, 100, 100]), np.array([180, 255, 255]))
    ],

    "green": [
        (np.array([35, 70, 70]), np.array([85, 255, 255]))
    ],

    "blue": [
        (np.array([90, 70, 70]), np.array([130, 255, 255]))
    ],

    "yellow": [
        (np.array([20, 100, 100]), np.array([35, 255, 255]))
    ]
}

while True:

    success, frame = cap.read()

    if not success:
        print("Camera read error!")
        break

    # Convert BGR image to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    for color, ranges in color_ranges.items():

        # Create mask
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in ranges:
            color_mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.bitwise_or(mask, color_mask)

        # Remove small noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        # Find contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            # Ignore small detections
            if area < 500:
                continue

            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Center of detected object
            center_x = x + w // 2
            center_y = y + h // 2

            # Draw bounding box and center
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            # Display information
            cv2.putText(
                frame,
                f"{color}: ({center_x}, {center_y})",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

            print(
                f"{color} detected at "
                f"({center_x}, {center_y})"
            )

    # Display camera feed
    cv2.imshow("Dofbot Color Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
