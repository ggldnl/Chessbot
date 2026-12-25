"""
Gripper test. Connect only the gripper motor, the script will find its id by itself.

The script starts with the torque off, it asks to turn the gripper by hand to closed and then to open it a bit to learn the opening direction. The closed position becomes the middle of the encoder (2047).

python -m chessbot.test.gripper  # Ctrl+C to quit
"""

import argparse
import os
import sys
import termios
import time
import tty

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode

from chessbot import config


NAME = "gripper"
OPEN_DEGREES = 50
SPEED = 90
TORQUE = 50
ACCELERATION = 20


# Small utilities to avoid repeating NAME and normalize=False each time
def read(register):
    return bus.read(register, NAME, normalize=False)

def write(register, value):
    bus.write(register, NAME, value, normalize=False)


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Test the gripper")
    parser.add_argument("--port", default=config.ARM_PORT)
    parser.add_argument("--speed", type=float, default=SPEED, help="degrees per second")
    parser.add_argument("--torque", type=float, default=TORQUE, help="torque limit, percent of the maximum")
    args = parser.parse_args()
    
    if args.speed < 0:
        parser.error(f"Speed must be positive. {args.speed} supplied instead.")
    
    if not 0 < args.torque <= 100:
        parser.error(f"Torque percentage must be between 0 and 100. {args.torque} supplied instead.")

    if not os.path.exists(args.port):
        raise SystemExit(f"No {args.port} device found.")

    # Find the motor
    print("Looking for the motor...")
    found = [(baudrate, i) for baudrate, ids in FeetechMotorsBus.scan_port(args.port).items() for i in ids]
    
    if len(found) != 1:
        raise SystemExit(f"Expected one motor, found {len(found)} (baud rate, id): {found}")
    baudrate, motor_id = found[0]
    print(f"Found id {motor_id} at {baudrate} baud")

    # Connect to it
    bus = FeetechMotorsBus(args.port, {NAME: Motor(motor_id, "sts3215", MotorNormMode.DEGREES)})
    bus._connect(handshake=False)
    bus.set_baudrate(baudrate)

    # Disable torque and wait for user input (waiting for gripper to be closed)    
    bus.disable_torque()
    write("Operating_Mode", OperatingMode.POSITION.value)
    input("Torque off. Turn the gripper by hand to CLOSED, then press any key")
    
    # Set closing position
    bus.set_half_turn_homings()  # also clears the position limits
    time.sleep(0.1)
    closed = read("Present_Position")
    if abs(closed - 2047) > 20:
        raise SystemExit(f"Closed reads {closed} instead of 2047: power the motor off and on, then retry")

    # Wait for user input (gripper must be slightly opened)
    input("Now turn it a bit towards OPEN (10 degrees are enough), then press any key")
    here = read("Present_Position")
    turned = (here - closed) * 360 / 4096
    if not 3 < abs(turned) < 90:
        raise SystemExit(f"It turned by {turned:.0f} degrees, expected about 10")
    direction = 1 if turned > 0 else -1
    opened = closed + direction * round(OPEN_DEGREES * 4096 / 360)
    print(f"Turned by {turned:.0f} degrees. Open will be at {direction * OPEN_DEGREES} degrees from closed")

    # Write some servo parameters
    write("P_Coefficient", 16)
    write("I_Coefficient", 0)
    write("D_Coefficient", 32)
    write("Acceleration", ACCELERATION)
    write("Goal_Velocity", int(args.speed * 4096 / 360))
    write("Torque_Limit", int(args.torque * 10))
    write("Goal_Position", here)  # where it is now, so that it does not jump
    bus.enable_torque()
    
    try:

        is_open = False
        while True:
            msg = f"Gripper is not {is_open}. Press any key to {'close' if is_open else 'open'} it, Ctrl+C to quit"
            input("Press any key to open/close the gripper, Ctrl+C to quit")
            is_open = not is_open
            write("Goal_Position", opened if is_open else closed)

    except KeyboardInterrupt:
        pass
    finally:
        bus.disconnect(disable_torque=True)
        print("Resources released")
