"""
Driver of the arm: five STS3215 servos on LeRobot's Feetech bus.

Joints are in the units of the model (see kinematics.py): metres for the lift, radians for the others.

The motors only know their angle within a turn when they are powered on, so each joint needs a reference:
- shoulder, elbow, wrist and gripper turn less than a full turn. They are calibrated once, moving them by hand from
  stop to stop: the middle of that range is the middle of the range in the model
- the lift makes several turns, and has to find its place every time. home() raises it slowly until it stalls against
  the cap at the top, away from the board and the pieces

All the moves go through travel(): the joints start and stop together, along a smooth profile sent to the motors as a
stream of goals. Several threads can use the driver, since the dashboard reads the arm while it moves.

python -m chessbot.manipulation.arm setup  # give the motors their ids, connecting one at a time
python -m chessbot.manipulation.arm status  # supply voltage, temperatures and positions
"""

import json
import logging
import threading
import time
from dataclasses import asdict

import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode

from chessbot import config
from chessbot.manipulation.kinematics import GRIPPER, JOINTS, LIFT, LIMITS

log = logging.getLogger(__name__)

TURN = 4096  # ticks
UNITS = {name: 2 * np.pi / TURN for name in JOINTS} | {LIFT: config.ARM_LIFT_LEAD / TURN}  # what a tick is worth
SPEEDS = {name: np.radians(config.ARM_SPEED) for name in JOINTS} | {LIFT: config.ARM_LIFT_SPEED}  # per second
CALIBRATED = [name for name in JOINTS if name != LIFT]

RATE = 100  # goals per second
PEAK = 1.875  # peak speed of the smooth profile over its average speed
MIN_SECONDS = 0.3  # shortest move, or a tiny one would be a kick
SETTLE_SECONDS = 1.0  # time to arrive once the last goal is sent
ARRIVED = {name: np.radians(1) for name in JOINTS} | {LIFT: 0.001}  # this close to the goal

RANGE_ERROR = 6  # degrees between the range of a joint moved by hand and the one in the model. Half of it ends up in the angles
MAX_SPEED = 3000  # ticks per second, just under what the motors do unloaded
MAX_TICKS = 30719  # the motors count up to 7.5 turns on each side
HOMING_TORQUE = 150  # out of 1000, enough to raise the arm but gentle on the cap
STALL = 1024  # ticks the lift stays behind its goal once it hits the cap
FULL_TORQUE = 1000


class Stopped(Exception):
    # Raised when a move is stopped before the end
    pass


def make_bus():
    return FeetechMotorsBus(config.ARM_PORT, {name: Motor(i, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(JOINTS, start=1)})


class ArmDriver:

    def __init__(self):
        self.bus = make_bus()
        self.lock = threading.RLock()  # held at every access to the bus
        self.calibration = None  # {joint: MotorCalibration}
        self.top = None  # ticks of the lift at the top, None until it is homed
        self.goal = None  # the last joints sent, None until the arm is homed or with the torque off

    # Connection and calibration

    def connect(self):
        # Opens the bus with the torque off
        with self.lock:
            self.bus.connect()
            self.bus.disable_torque()
            if config.ARM_CALIBRATION_FILE.exists():
                self.load_calibration({name: MotorCalibration(**c) for name, c in json.loads(config.ARM_CALIBRATION_FILE.read_text()).items()})

    def disconnect(self):
        with self.lock:
            self.goal = None
            if self.bus.is_connected:
                self.bus.disconnect(disable_torque=True)

    def load_calibration(self, calibration):
        # Write the calibration and the settings to the motors. A range of 0-0 lets the lift make several turns
        self.calibration = calibration | {LIFT: MotorCalibration(id=JOINTS.index(LIFT) + 1, drive_mode=0, homing_offset=0, range_min=0, range_max=0)}
        self.bus.calibration = self.calibration
        if not self.bus.is_calibrated:  # they are kept in the EEPROM, don't wear it for nothing
            self.bus.write_calibration(self.calibration)
        self.bus.configure_motors()
        for name in JOINTS:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
            self.bus.write("P_Coefficient", name, config.ARM_STIFFNESS)
            self.bus.write("I_Coefficient", name, 0)
            self.bus.write("D_Coefficient", name, 32)
            self.bus.write("Goal_Velocity", name, MAX_SPEED, normalize=False)  # travel() sets the pace, not the motors
        self.bus.write("Max_Torque_Limit", GRIPPER, 500)  # squeeze the pieces at half torque at most, or it burns
        self.bus.write("Protection_Current", GRIPPER, 250)
        self.bus.write("Overload_Torque", GRIPPER, 25)

    def start_calibration(self):
        # Turns the torque off. Where the joints are now, about the middle of their range, becomes half a turn, so that
        # they don't cross the 0 of the encoder
        with self.lock:
            # Once powered the motors count past a full turn, and the offset of a joint that crossed 0 since then can't be stored
            ticks, stored = self.read_ticks(), self.bus.read_calibration()
            crossed = [name for name in CALIBRATED if not 0 <= ticks[name] + stored[name].homing_offset < TURN - 1]
            if crossed:
                raise RuntimeError(f"{', '.join(crossed)} crossed the 0 of the encoder: power the motors off, put the joints in the middle of their range, power them on and start again")
            self.bus.disable_torque()
            self.goal, self.top, self.calibration = None, None, None
            self.homing_offsets = self.bus.set_half_turn_homings(CALIBRATED)

    def finish_calibration(self, low, high):
        # low and high: the ticks of the joints at their two stops
        for name in CALIBRATED:
            swept = np.degrees((high[name] - low[name]) * UNITS[name])
            expected = np.degrees(np.ptp(LIMITS[name]))
            if abs(swept - expected) > RANGE_ERROR:
                raise RuntimeError(f"{name} moved by {swept:.0f} degrees, the model has {expected:.0f}: move it from stop to stop, then finish")
            log.info("%s moved by %.0f degrees, %.0f in the model", name, swept, expected)
        calibration = {
            name: MotorCalibration(id=self.bus.motors[name].id, drive_mode=0, homing_offset=self.homing_offsets[name], range_min=low[name], range_max=high[name])
            for name in CALIBRATED
        }
        with self.lock:
            self.load_calibration(calibration)
        config.ARM_CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.ARM_CALIBRATION_FILE.write_text(json.dumps({name: asdict(c) for name, c in calibration.items()}, indent=1))

    # Reading

    def read_ticks(self):
        with self.lock:
            return self.bus.sync_read("Present_Position", normalize=False, num_retry=2)

    def read(self):
        # The joints now. The lift is None until it is homed
        ticks = self.read_ticks()
        return {name: None if name == LIFT and self.top is None else self.to_joint(name, ticks[name]) for name in JOINTS}

    def status(self):
        with self.lock:
            voltage = self.bus.sync_read("Present_Voltage", normalize=False, num_retry=2)
            temperature = self.bus.sync_read("Present_Temperature", normalize=False, num_retry=2)
        return {name: {"voltage": voltage[name] / 10, "temperature": temperature[name]} for name in JOINTS}

    def reference(self, name):
        # A joint and its ticks at the same place: the top of the lift, the middle of the others
        if name == LIFT:
            return LIMITS[LIFT][1], self.top
        c = self.calibration[name]
        return sum(LIMITS[name]) / 2, (c.range_min + c.range_max) / 2

    def to_joint(self, name, ticks):
        joint, at = self.reference(name)
        return joint + config.ARM_SIGNS[name] * (ticks - at) * UNITS[name]

    def to_ticks(self, name, value):
        joint, at = self.reference(name)
        return round(at + config.ARM_SIGNS[name] * (value - joint) / UNITS[name])

    # Moving

    def torque_off(self):
        with self.lock:
            self.goal = None
            self.bus.disable_torque()

    def check_voltage(self):
        high = {name: s["voltage"] for name, s in self.status().items() if s["voltage"] > config.ARM_MAX_VOLTAGE}
        if high:
            raise RuntimeError(f"The supply voltage is too high for these motors (max {config.ARM_MAX_VOLTAGE} V): {high}")

    def hold(self):
        # Stop where the arm is now
        with self.lock:
            ticks = self.read_ticks()
            self.bus.sync_write("Goal_Position", ticks, normalize=False)
            if self.top is not None:
                self.goal = {name: self.to_joint(name, ticks[name]) for name in JOINTS}

    def home(self, stop):
        # Turn the torque on and raise the lift until it stalls against the cap. The other joints hold
        self.check_voltage()
        self.goal, self.top = None, None
        with self.lock:
            self.hold()  # or the arm would jump to the last goal of the motors
            self.bus.write("Torque_Limit", LIFT, HOMING_TORQUE)
            self.bus.enable_torque()
        start = goal = ticks = self.read_ticks()[LIFT]
        step = config.ARM_SIGNS[LIFT] * config.ARM_LIFT_SPEED / UNITS[LIFT] / RATE
        longest = 1.2 * LIMITS[LIFT][1] / UNITS[LIFT] + STALL
        try:
            while abs(goal - ticks) < STALL:
                goal += step
                if stop.is_set():
                    raise Stopped()
                if abs(goal - start) > longest:
                    raise RuntimeError("The lift did not find the top: check ARM_LIFT_LEAD and the coupler")
                if abs(goal) > MAX_TICKS:
                    raise RuntimeError("The lift is out of turns: turn the screw by hand to raise the carriage, then power the motors off and on")
                with self.lock:
                    self.bus.sync_write("Goal_Position", {LIFT: round(goal)}, normalize=False)
                time.sleep(1 / RATE)
                ticks = self.read_ticks()[LIFT]
            self.top = ticks
            if abs(self.to_ticks(LIFT, 0)) > MAX_TICKS:
                self.top = None
                raise RuntimeError("The lift has not enough turns to reach the board: power the motors off and on with the carriage at the top")
        finally:
            with self.lock:
                self.hold()
                self.bus.write("Torque_Limit", LIFT, FULL_TORQUE)

    def travel(self, target, speed, stop):
        # Move some or all of the joints to target and wait for them. speed goes up to 1, full speed. When the stop event
        # is set the arm holds where it is and Stopped is raised
        start = {name: self.goal[name] for name in target}
        target = {name: float(np.clip(value, *LIMITS[name])) for name, value in target.items()}
        seconds = max(MIN_SECONDS, max(PEAK * abs(target[name] - start[name]) / (SPEEDS[name] * speed) for name in target))
        begin = time.monotonic()
        t = 0
        while t < 1:
            time.sleep(1 / RATE)
            if stop.is_set():
                self.hold()
                raise Stopped()
            t = min((time.monotonic() - begin) / seconds, 1)
            s = t ** 3 * (10 - 15 * t + 6 * t ** 2)  # minimum jerk
            goal = {name: start[name] + s * (target[name] - start[name]) for name in target}
            with self.lock:
                self.bus.sync_write("Goal_Position", {name: self.to_ticks(name, value) for name, value in goal.items()}, normalize=False)
                self.goal = self.goal | goal

        # The gripper is not expected to arrive: it stops on the piece
        deadline = time.monotonic() + SETTLE_SECONDS
        while late := {name: here - target[name] for name, here in self.read().items() if name in target and name != GRIPPER and abs(here - target[name]) > ARRIVED[name]}:
            if stop.is_set():
                self.hold()
                raise Stopped()
            if time.monotonic() > deadline:
                log.warning("The arm did not arrive: %s", ", ".join(f"{name} {error * 1000:+.1f} mm" if name == LIFT else f"{name} {np.degrees(error):+.1f} degrees" for name, error in late.items()))
                return
            time.sleep(0.02)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Set up the motors of the arm. Calibration and moves are on the dashboard")
    parser.add_argument("command", choices=["setup", "status"])
    args = parser.parse_args()

    if args.command == "setup":
        bus = make_bus()
        for name in JOINTS:
            input(f"Connect only the {name} motor, then press Enter")
            bus.setup_motor(name)
            print(f"{name} has id {bus.motors[name].id}")
    else:
        driver = ArmDriver()
        driver.bus.connect()
        try:
            ticks = driver.read_ticks()
            for name, s in driver.status().items():
                print(f"{name:<9} id {driver.bus.motors[name].id}  {s['voltage']:4.1f} V  {s['temperature']:3d} °C  {ticks[name]} ticks")
            driver.check_voltage()
        finally:
            driver.bus.disconnect(disable_torque=False)
