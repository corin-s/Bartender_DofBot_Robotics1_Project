"""
Laura Phan and Rosanna Lu
12-09-2026

Doftbot arm is given set of joints for desired colored cup. Using FK 
it determines the end effector position of the cup. Then the arm will 
pour to the cup into main serving cup. Using IK the arm will use the 
end effector position to find the joint angles of the original cup 
postion. 
"""

import argparse
import glob
import os
import queue
import re
import shlex
import struct
import subprocess
import sys
import threading
import time
from collections import Counter

import numpy as np
from FK_DofbotKinematics import fk_Dofbot
from InverseKinematics import invkin_subproblems_Dofbot
from Arm_Lib import Arm_Device

WIDTH = 640
HEIGHT = 480
FRAME_HEADER = struct.Struct("!I")
MAX_JPEG_SIZE = 4 * 1024 * 1024
PREVIEW_WINDOW = "DOFBOT Bartender Camera"
COLORS = ("red", "yellow", "green", "blue")
WELCOME = (
    "Welcome to the Dofbot Bartender, pick a set of colors to pour by writing "
    "red, yellow, green, or blue. To finish inputting the recipe, type 0."
)
DEFAULT_POSE = (125, 135, 5, 6, 90, 25)
SCENE_2_JOINT_1 = 55
CUP_SLOTS = {
    1: (("left", 130, (105, 220, 225, 327)),
        ("right", 110, (435, 218, 560, 330))),
    2: (("left", 60, (90, 173, 215, 290)),
        ("right", 40, (438, 194, 567, 330))),
}
PICKUP_JOINTS_2_TO_5 = (30, 40, 90, 90)
POUR_JOINT_1 = 90
OPEN_ANGLE = 25
GRIP_ANGLE = 130
POSE_MOVE_MS = 1500
GRIPPER_MOVE_MS = 1000
LIFT_MOVE_MS = 1500
WRIST_MOVE_MS = 1500
STEP_DELAY_SECONDS = 2
VIEW_MOVE_ATTEMPTS = 3
VIEW_ANGLE_TOLERANCE = 3
SERVO_READ_DELAY = 0.02
POUR_HOLD_SECONDS = 2
WARMUP_FRAMES = 4
SCAN_FRAMES = 7
MIN_VOTES = 5
MIN_COLOR_PIXELS = 350
COLOR_LEAD = 1.35

COLOR_RANGES = {
    "red": [((0, 100, 80), (10, 255, 255)),
            ((170, 100, 80), (180, 255, 255))],
    "green": [((35, 70, 70), (85, 255, 255))],
    "blue": [((90, 70, 70), (130, 255, 255))],
    "yellow": [((20, 100, 100), (35, 255, 255))],
}


def camera_candidates(cv2, source):
    devices = [path for path in glob.glob("/dev/video*")
               if re.fullmatch(r"/dev/video[0-9]+", path)]
    devices.sort(key=lambda path: int(path[len("/dev/video"):]))
    if source not in ("auto", "csi"):
        devices = ["/dev/video" + source if source.isdigit() else source]
    if source != "csi":
        for device in devices:
            node = re.fullmatch(r"/dev/video([0-9]+)", device)
            if node is None:
                node = re.fullmatch(r"/dev/video([0-9]+)", os.path.realpath(device))
            target = int(node.group(1)) if node else device
            yield device, target, cv2.CAP_V4L2
    if source in ("auto", "csi"):
        pipeline = (
            "nvarguscamerasrc ! video/x-raw(memory:NVMM), format=(string)NV12 ! "
            "nvvidconv ! video/x-raw, width=(int)640, height=(int)480, "
            "format=(string)BGRx ! videoconvert ! video/x-raw, "
            "format=(string)BGR ! appsink drop=true max-buffers=1 sync=false"
        )
        yield "Jetson CSI (Argus)", pipeline, cv2.CAP_GSTREAMER


def open_camera(cv2, source):
    for label, target, backend in camera_candidates(cv2, source):
        camera = cv2.VideoCapture()
        try:
            if camera.open(target, backend):
                if backend == cv2.CAP_V4L2:
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                success, frame = camera.read()
                if success and frame is not None and frame.ndim == 3 and frame.shape[2] == 3:
                    return camera, frame
        except cv2.error as error:
            print("{}: {}".format(label, error), file=sys.stderr)
        camera.release()
    raise RuntimeError(
        "No color frames from the Jetson camera. Run 'v4l2-ctl --list-devices' "
        "and 'ls -l /dev/video*' on the Jetson. For CSI, check that Jetson "
        "OpenCV has GStreamer support and the nvarguscamerasrc plugin is installed."
    )


def read_recipe():
    print(WELCOME, flush=True)
    recipe = []
    while True:
        color = input("Color> ").strip().lower()
        if color == "0":
            return recipe
        if color in recipe:
            print("{} is already in the recipe. Choose a different color or type 0.".format(color), flush=True)
        elif color in COLORS:
            recipe.append(color)
        else:
            print("Enter red, yellow, green, or blue, or type 0 to finish.", flush=True)


def make_color_mask(cv2, np, hsv, kernel, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        touches_side = x == 0 or x + width == WIDTH
        touches_top_or_bottom = y == 0 or y + height == HEIGHT
        if (touches_side or touches_top_or_bottom) and (width >= 100 or height >= 100):
            cv2.drawContours(mask, [contour], -1, 0, cv2.FILLED)
    return mask


def classify_slot(scores):
    ranked = sorted(scores, key=scores.get, reverse=True)
    first, second = ranked[:2]
    if scores[first] >= MIN_COLOR_PIXELS and scores[first] >= COLOR_LEAD * scores[second]:
        return first
    return None


def classify_frame(cv2, np, frame, slots, kernel):
    if frame.shape[:2] != (HEIGHT, WIDTH):
        frame = cv2.resize(frame, (WIDTH, HEIGHT))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = {color: make_color_mask(cv2, np, hsv, kernel, COLOR_RANGES[color]) for color in COLORS}
    results = {}
    for side, _, (x1, y1, x2, y2) in slots:
        scores = {color: cv2.countNonZero(mask[y1:y2, x1:x2]) for color, mask in masks.items()}
        results[side] = classify_slot(scores)
    return results


def collect_scene(cv2, np, scene, read_frame):
    slots = CUP_SLOTS[scene]
    kernel = np.ones((5, 5), dtype=np.uint8)
    votes = {side: Counter() for side, _, _ in slots}
    for index in range(WARMUP_FRAMES + SCAN_FRAMES):
        ok, frame = read_frame()
        if not ok or frame is None:
            raise RuntimeError("Camera read failed in scene {}.".format(scene))
        if index >= WARMUP_FRAMES:
            for side, color in classify_frame(cv2, np, frame, slots, kernel).items():
                votes[side][color] += 1

    result = {}
    for side, _, _ in slots:
        label, count = votes[side].most_common(1)[0]
        if label is not None and count >= MIN_VOTES:
            result[side] = label
    print("Scene {}: left = {}, right = {}.".format(
        scene, result.get("left", "uncertain"), result.get("right", "uncertain")), flush=True)
    return result


def scan_scene(cv2, np, source, scene):
    camera, _ = open_camera(cv2, source)
    try:
        return collect_scene(cv2, np, scene, camera.read)
    finally:
        camera.release()


class PreviewCamera:
    def __init__(self, cv2, source, stream):
        self.cv2 = cv2
        self.stream = stream
        self.camera, self.frame = open_camera(cv2, source)
        self.changed = threading.Condition()
        self.stopping = threading.Event()
        self.sequence = 0
        self.error = None
        self.thread = threading.Thread(target=self.capture, daemon=True)

    def capture(self):
        try:
            while not self.stopping.is_set():
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera stopped delivering frames.")
                with self.changed:
                    self.frame = frame
                    self.sequence += 1
                    self.changed.notify_all()
                frame = self.cv2.resize(frame, (WIDTH, HEIGHT))
                ok, jpeg = self.cv2.imencode(".jpg", frame, [self.cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    raise RuntimeError("Could not encode a camera preview frame.")
                payload = jpeg.tobytes()
                self.stream.write(FRAME_HEADER.pack(len(payload)))
                self.stream.write(payload)
                self.stream.flush()
        except (OSError, RuntimeError, self.cv2.error) as error:
            with self.changed:
                self.error = error
                self.changed.notify_all()
        finally:
            self.camera.release()

    def scan(self, np, scene):
        with self.changed:
            sequence = self.sequence

        def read_frame():
            nonlocal sequence
            with self.changed:
                changed = self.changed.wait_for(
                    lambda: self.sequence > sequence or self.error is not None, timeout=5)
                if self.error is not None:
                    raise RuntimeError("Camera preview failed: {}".format(self.error))
                if not changed:
                    return False, None
                sequence = self.sequence
                return True, self.frame

        return collect_scene(self.cv2, np, scene, read_frame)


def receive_preview(stream, frames, finished, errors):
    try:
        while True:
            header = stream.read(FRAME_HEADER.size)
            if not header:
                return
            if len(header) != FRAME_HEADER.size:
                raise RuntimeError("The camera stream ended mid-frame.")
            size, = FRAME_HEADER.unpack(header)
            if not 0 < size <= MAX_JPEG_SIZE:
                raise RuntimeError("Unexpected output from the Jetson. Copy the updated script to it first.")
            payload = stream.read(size)
            if len(payload) != size:
                raise RuntimeError("The camera stream ended mid-frame.")
            try:
                frames.get_nowait()
            except queue.Empty:
                pass
            frames.put_nowait(payload)
    except (OSError, RuntimeError) as error:
        errors.append(error)
    finally:
        finished.set()


def preview_on_laptop(args, cv2, np):
    remote = "python3 -u {} --send-preview --camera-source {}".format(
        shlex.quote(args.remote_script), shlex.quote(args.camera_source or "auto"))
    if args.scan_only:
        remote += " --scan-only"
    frames = queue.Queue(maxsize=1)
    finished = threading.Event()
    errors = []
    window_open = False
    show_window = True
    with subprocess.Popen(["ssh", "-T", "--", args.host, remote], stdout=subprocess.PIPE) as ssh:
        reader = threading.Thread(target=receive_preview, args=(ssh.stdout, frames, finished, errors), daemon=True)
        reader.start()
        try:
            while not finished.is_set():
                if window_open:
                    try:
                        closed = (cv2.waitKey(1) & 0xFF == ord("q") or
                                  cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1)
                        if closed:
                            cv2.destroyWindow(PREVIEW_WINDOW)
                    except cv2.error:
                        closed = True
                    if closed:
                        window_open = False
                        show_window = False
                try:
                    payload = frames.get(timeout=0.05)
                except queue.Empty:
                    continue
                if show_window:
                    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        if not window_open:
                            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
                            window_open = True
                            cv2.resizeWindow(PREVIEW_WINDOW, WIDTH, HEIGHT)
                        cv2.imshow(PREVIEW_WINDOW, frame)
            if errors:
                raise errors[0]
            status = ssh.wait()
            if status:
                raise RuntimeError("Jetson command exited with status {}.".format(status))
        finally:
            if ssh.poll() is None:
                ssh.terminate()
            reader.join(timeout=2)
            if window_open:
                cv2.destroyAllWindows()


def find_cup(arm, scan, color, current_scene):
    other_scene = 3 - current_scene
    for scene in (current_scene, other_scene):
        if scene != current_scene:
            turn_to_view(arm, scene)
        detected = scan(scene)
        matches = [(side, angle) for side, angle, _ in CUP_SLOTS[scene] if detected.get(side) == color]
        if matches:
            side, angle = matches[0]
            return scene, side, angle
    return other_scene, None, None


def confirm_pose_move(arm, label, pose, move, first_joint=1, quiet=False):
    for attempt in range(1, VIEW_MOVE_ATTEMPTS + 1):
        move()
        time.sleep(STEP_DELAY_SECONDS)
        mismatches = []
        for joint, target in enumerate(pose, start=first_joint):
            actual = arm.Arm_serial_servo_read(joint)
            time.sleep(SERVO_READ_DELAY)
            if actual is None:
                actual = arm.Arm_serial_servo_read(joint)
                time.sleep(SERVO_READ_DELAY)
            if actual is None:
                mismatches.append("joint {}: no readback (target {}°)".format(joint, target))
            elif abs(actual - target) > VIEW_ANGLE_TOLERANCE:
                mismatches.append("joint {}: read {}° (target {}°)".format(joint, actual, target))
        if not mismatches:
            return

        details = "; ".join(mismatches)
        if not quiet and attempt < VIEW_MOVE_ATTEMPTS:
            print("{} not confirmed ({}). Retrying.".format(label, details), flush=True)
    if quiet:
        raise SystemExit(1)
    raise RuntimeError("{} not confirmed after {} attempts ({}). Recipe stopped.".format(
        label, VIEW_MOVE_ATTEMPTS, details))


def move_to_scene_1(arm):
    confirm_pose_move(arm, "Scene 1 viewing pose", DEFAULT_POSE,
                      lambda: arm.Arm_serial_servo_write6(*DEFAULT_POSE, POSE_MOVE_MS))


def turn_to_view(arm, scene):
    joint_1 = DEFAULT_POSE[0] if scene == 1 else SCENE_2_JOINT_1
    pose = (joint_1,) + DEFAULT_POSE[1:]
    confirm_pose_move(arm, "Scene {} viewing pose".format(scene), pose,
                      lambda: arm.Arm_serial_servo_write(1, joint_1, POSE_MOVE_MS))


def return_to_view_after_pour(arm, scene):
    joint_1 = arm.Arm_serial_servo_read(1)
    time.sleep(SERVO_READ_DELAY)
    if joint_1 is None:
        joint_1 = DEFAULT_POSE[0] if scene == 1 else SCENE_2_JOINT_1
    target_pose = (joint_1,) + DEFAULT_POSE[1:]

    def restore_joints_2_to_6():
        arm.Arm_serial_servo_write6(*target_pose, POSE_MOVE_MS)

    confirm_pose_move(arm, "Reset of joints 2–6", DEFAULT_POSE[1:], restore_joints_2_to_6,
                      first_joint=2)
    turn_to_view(arm, scene)



def calculate_return_position(pickup_joints):
    """
    Use FK to calculate the pickup pose, then IK to recover joint angles
    for that same pose.

    pickup_joints contains the five arm joint angles (not the gripper).
    Returns a 5-element tuple suitable for Arm_serial_servo_write6().
    """
    original = np.asarray(pickup_joints, dtype=float).reshape(5)

    # Forward kinematics: joint angles -> end-effector pose.
    pickup_rotation, pickup_position = fk_Dofbot(original)
    rotation_matrix = pickup_rotation.as_matrix()
    position_vector = np.asarray(pickup_position, dtype=float).reshape(3)

    print("\nFK pickup pose:")
    print("Rotation:")
    print(np.round(rotation_matrix, 5))
    print("Position (m):")
    print(np.round(position_vector, 5))

    # Inverse kinematics: end-effector pose -> possible joint configurations.
    solutions = invkin_subproblems_Dofbot(rotation_matrix, position_vector)

    if solutions.size == 0 or solutions.shape[1] == 0:
        raise RuntimeError(
            "FK/IK return calculation failed: IK found no solutions "
            "for pickup joints {}.".format(tuple(original))
        )

    # IK angles are periodic. Shift each solution by multiples of 360 degrees
    # to find the equivalent representation closest to the original angles.
    adjusted_solutions = np.empty_like(solutions, dtype=float)
    for column in range(solutions.shape[1]):
        candidate = solutions[:, column]
        adjusted_solutions[:, column] = (
            candidate + 360.0 * np.round((original - candidate) / 360.0)
        )

    errors = np.linalg.norm(adjusted_solutions - original.reshape(5, 1), axis=0)
    best_index = int(np.argmin(errors))
    return_joints = adjusted_solutions[:, best_index]

    if not np.all(np.isfinite(return_joints)):
        raise RuntimeError("IK returned non-finite joint angles.")

    # The current program commands servo angles in the 0–270 degree range
    # (for example, the wrist is commanded to 220 degrees). Stop rather than
    # send an out-of-range IK result to the physical arm.
    if np.any(return_joints < 0) or np.any(return_joints > 270):
        raise RuntimeError(
            "IK's nearest solution is outside the configured 0–270 degree "
            "servo command range: {}. Check the FK/IK angle convention and "
            "servo calibration before moving the arm.".format(
                np.round(return_joints, 2).tolist()
            )
        )

    print("\nIK return joint angles:")
    print(np.round(return_joints, 3))
    print("Difference from pickup angles (degrees):")
    print(np.round(return_joints - original, 3))

    return tuple(float(angle) for angle in return_joints)


def pick_up_and_pour(arm, cup_joint_1):
    pickup_joints = (cup_joint_1,) + PICKUP_JOINTS_2_TO_5

    # Calculate the same pickup pose through FK, then recover it through IK.
    return_joints = calculate_return_position(pickup_joints)
    arm.Arm_serial_servo_write6(*pickup_joints, OPEN_ANGLE, POSE_MOVE_MS)
    time.sleep(STEP_DELAY_SECONDS)

    arm.Arm_serial_servo_write(6, GRIP_ANGLE, GRIPPER_MOVE_MS)
    time.sleep(STEP_DELAY_SECONDS)

    arm.Arm_serial_servo_write(3, 70, LIFT_MOVE_MS)
    time.sleep(STEP_DELAY_SECONDS)

    arm.Arm_serial_servo_write(1, POUR_JOINT_1, POSE_MOVE_MS)
    time.sleep(STEP_DELAY_SECONDS)

    arm.Arm_serial_servo_write(5, 220, WRIST_MOVE_MS)
    time.sleep(WRIST_MOVE_MS / 1000 + POUR_HOLD_SECONDS)

    arm.Arm_serial_servo_write(5, 90, WRIST_MOVE_MS)
    time.sleep(WRIST_MOVE_MS / 1000)

    arm.Arm_serial_servo_write(1, cup_joint_1, POSE_MOVE_MS)
    time.sleep(STEP_DELAY_SECONDS)

    # Return to the cup's original end-effector pose using IK joint angles.
    arm.Arm_serial_servo_write6(*return_joints, GRIP_ANGLE, POSE_MOVE_MS)
    time.sleep(STEP_DELAY_SECONDS)

    arm.Arm_serial_servo_write(6, OPEN_ANGLE, GRIPPER_MOVE_MS)
    time.sleep(GRIPPER_MOVE_MS / 1000)


def run_recipe(arm, scan, recipe, scan_only):
    skipped = []
    current_scene = 1
    for index, color in enumerate(recipe):
        print("\nSearching for {}.".format(color), flush=True)
        current_scene, side, joint_1 = find_cup(arm, scan, color, current_scene)
        if joint_1 is None:
            print("Could not locate {}; skipping it.".format(color), flush=True)
            skipped.append(color)
            continue
        print("{}: scene {}, {}, cup joint 1 = {}.".format(
            color, current_scene, side, joint_1), flush=True)
        if not scan_only:
            pick_up_and_pour(arm, joint_1)
            if index + 1 == len(recipe):
                current_scene = 1
            return_to_view_after_pour(arm, current_scene)

    if current_scene != 1:
        turn_to_view(arm, 1)
    if skipped:
        print("Colors skipped: {}.".format(", ".join(skipped)), flush=True)
    print("Returned to scene 1.", flush=True)


def run_on_jetson(args, scan):

    arm = Arm_Device()
    time.sleep(0.2)
    move_to_scene_1(arm)
    recipe = read_recipe()
    if recipe:
        run_recipe(arm, scan, recipe, args.scan_only)


def stream_from_jetson(args, cv2, np, source):
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as stream:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        camera = PreviewCamera(cv2, source, stream)
        camera.thread.start()
        try:
            run_on_jetson(args, lambda scene: camera.scan(np, scene))
        finally:
            camera.stopping.set()
            camera.thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description="Search two camera scenes and pour a DOFBOT recipe.")
    parser.add_argument("--camera", nargs="?", const="preview",
                        help="Without a value, display the camera on your laptop. A device value selects a Jetson source.")
    parser.add_argument("--camera-source", help="Jetson camera source: auto, csi, or a /dev/video path/index")
    parser.add_argument("--host", default="group1@192.168.1.78", help="SSH destination for laptop preview")
    parser.add_argument("--remote-script", default="Downloads/dofbot_bartender.py", help="Script path on the Jetson")
    parser.add_argument("--send-preview", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scan-only", action="store_true",
                        help="Move to the viewing poses and identify cups without picking them up")
    args = parser.parse_args()

    try:
        import cv2
        import numpy as np

        source = args.camera_source or args.camera or "auto"
        if args.send_preview:
            stream_from_jetson(args, cv2, np, source)
        elif args.camera == "preview":
            preview_on_laptop(args, cv2, np)
        else:
            run_on_jetson(args, lambda scene: scan_scene(cv2, np, source, scene))
    except (KeyboardInterrupt, EOFError):
        print()
    except (ImportError, OSError, RuntimeError) as error:
        parser.exit(1, "Error: {}\n".format(error))


if __name__ == "__main__":
    main()
