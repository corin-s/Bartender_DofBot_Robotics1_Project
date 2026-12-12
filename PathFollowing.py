"""
Laura Phan
11-3-2026

Generate a joint-space path, execute the trajectory,
measure actual joint angles, calculate tracking error,
and plot the results.
"""

import numpy as np
import time
from Arm_Lib import Arm_Device
import matplotlib.pyplot as plt


""" Connect to Dofbot """
Arm = Arm_Device()
time.sleep(1)


""" Dofbot functions """

def moveJoint(jnum, ang, speedtime):
    Arm.Arm_serial_servo_write(jnum, ang, speedtime)


def readActualJointAngle(jnum):
    return Arm.Arm_serial_servo_read(jnum)


def readAllActualJointAngles():
    q = []

    for i in range(1, 6):
        angle = Arm.Arm_serial_servo_read(i)

        # Retry if the servo reading is invalid
        if angle is None or not np.isfinite(angle):
            time.sleep(0.1)
            angle = Arm.Arm_serial_servo_read(i)

        if angle is None or not np.isfinite(angle):
            raise ValueError(f"Failed to read joint {i}")

        q.append(angle)

    return np.array(q, dtype=float)


""" Generate joint-space path """

# q0 = np.array([90, 90, 90, 90, 90])
# qf = np.array([60, 0, 120,120,90])

# q0 = np.array([45, 90, 45, 45, 90])
# qf = np.array([75, 60, 150, 90, 164])

q0 = np.array([30, 145, 90, 15, 60])
qf = np.array([94, 78, 66, 54, 15])

N = 30

lamda = np.linspace(0, 1, N)

# Linear joint-space interpolation
qd = np.array([
    (1 - l) * q0 + l * qf
    for l in lamda
])


""" Execute trajectory """

speedtime = 1000  # Gives the servo 500 ms to execute each movement
dt = 0.5       # Time between path commands in seconds (waits 0.5 seconds)

q_actual = []
execution_time = []
start_time = time.time()

# Move through each desired configuration
for i in range(N):

    # Current path parameter
    l = lamda[i]

    # Desired joint configuration
    q_desired = qd[i]

    # Command joints 1-5
    for j in range(5):
        moveJoint(j + 1, q_desired[j], speedtime)
        time.sleep(dt)

    time.sleep(dt)

    # Read actual joint positions
    q_measured = readAllActualJointAngles()

    # Store first five joint measurements
    q_actual.append(q_measured[:5])
    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    execution_time.append(elapsed_time)

    print("Step:", i)
    #print(f"Lambda: {l:.3f}") 
    print("Lambda:", l)
    print("Time:", elapsed_time)
    print("Desired:", q_desired)
    print("Actual:", q_measured[:5])


# Convert measurements to numpy array
q_actual = np.array(q_actual)

""" Calculate tracking error """
#print("qd:", qd)
#print("q_actual", q_actual)

error = qd - q_actual

print("\nTracking Error:")
print(error)

# Calculate error norm at each step
perror = np.linalg.norm(error, axis=1)

print("\nPosition Error Norm:")
print(perror)

# Average absolute error (magnitude) for each joint
average_perror = np.mean(np.abs(error), axis=0)

print("\nAverage Error Norm for Each Joint:")
for j in range(5):
    print(f"Joint {j+1}: {average_perror[j]:.3f} degrees")

""" Minimum and Maximum Tracking Error """

for j in range(5):
    min_error = np.min(error[:, j])
    max_error = np.max(error[:, j])
    
    print("\nMin & Max Error")
    print(f"Joint {j+1}:")
    print(f"  Minimum Error: {min_error:.4f} degrees")
    print(f"  Maximum Error: {max_error:.4f} degrees")
    

""" Graphing 

Plot 1: Joint Angles vs Lambda
""" 
# TESTING - ONLY PRINTS OUT JOINT 2
# plt.figure(figsize=(8, 5))

# plt.plot(lamda, qd[:, 1], label="Desired Joint 2",
#          marker='o', linestyle='-')

# plt.plot(lamda, q_actual[:, 1], label="Actual Joint 2",
#          marker='x', linestyle='--')

# plt.xlabel("Lambda")
# plt.ylabel("Joint Angle (degrees)")
# plt.title("Joint 2: Desired vs Actual")
# plt.legend()
# plt.grid(True)
# plt.savefig("test.png", dpi=300, bbox_inches="tight")

# plt.show()

fig, axes = plt.subplots(5, 1, figsize=(10, 14), sharex=True)

for j in range(5):
    axes[j].plot(
        lamda,
        qd[:, j],
        marker="o",
        label="Desired"
    )

    axes[j].plot(
        lamda,
        q_actual[:, j],
        marker="x",
        linestyle="--",
        label="Actual"
    )

    axes[j].set_title(f"Joint {j+1}")
    axes[j].set_ylabel("Angle (degrees)")
    axes[j].legend()
    axes[j].grid(True)

axes[4].set_xlabel("Lambda")

plt.tight_layout()
plt.savefig("5_desVact.png", dpi=300, bbox_inches="tight")
plt.show()


plt.figure(figsize=(12, 7))

for j in range(5):

    plt.plot(
        lamda,
        qd[:, j],
        label=f"Joint {j+1} Desired"
    )

    plt.plot(
        lamda,
        q_actual[:, j],
        linestyle="--",
        marker="o",
        markersize=3,
        label=f"Joint {j+1} Actual"
    )

plt.xlabel("Lambda")
plt.ylabel("Joint Angle (degrees)")
plt.title("Desired vs Actual Joint Trajectories")

plt.legend(ncol=2)
plt.grid(True)

plt.tight_layout()
plt.savefig("plot1_joints_trajectory.png", dpi=300, bbox_inches="tight")
plt.show()

""" Plot 2: Lambda vs Time """

plt.figure(figsize=(10, 5))

plt.plot(execution_time, lamda, marker="o")

plt.xlabel("Time (seconds)")
plt.ylabel("Lambda")
plt.title("Lambda vs Time")
plt.grid(True)

plt.tight_layout()
plt.savefig("plot2_lambda_vs_time.png", dpi=300, bbox_inches="tight")
plt.show()

""" Plot 3: Tracking Error vs Time """

plt.figure(figsize=(10, 6))

for j in range(5):

    plt.plot(
        execution_time,
        error[:, j],
        marker="o",
        label=f"Joint {j+1}"
    )

plt.axhline(y=0, linestyle="--")

plt.xlabel("Time (seconds)")
plt.ylabel("Tracking Error (degrees)")
plt.title("Joint Tracking Error vs Time")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("plot3_tracking_error_vs_time.png", dpi=300, bbox_inches="tight")
plt.show()

""" Plot 4: Tracking Error vs Lambda """

plt.figure(figsize=(10, 6))

for j in range(5):

    plt.plot(
        lamda,
        error[:, j],
        marker="o",
        label=f"Joint {j+1}"
    )

plt.axhline(y=0, linestyle="--")

plt.xlabel("Lambda")
plt.ylabel("Tracking Error (degrees)")
plt.title("Joint Tracking Error vs Lambda")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("plot4_tracking_error_vs_lambda.png", dpi=300, bbox_inches="tight")
plt.show()


""" Release Dofbot """
del Arm
