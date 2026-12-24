"""
Driver of the real arm, a thin layer over LeRobot's SO-101 follower.

The calibration is LeRobot's, as in the SO-101 guide: hold the arm in the middle of its range, then move
every joint through its whole range. Power the arm already in the middle pose: the motors count past a
full turn once powered, and a joint that crossed the 0 of its encoder on the way cannot be calibrated.
LeRobot reads the joints in degrees, 0 in the middle of the range swept by hand (for wrist_roll, which turns
freely, the pose held at the start), and the gripper from 0 to 100 across its range. The motors stop at the
ends of the swept ranges, which can be wider than half a turn.

Here the joints are given in radians as in the URDF, so that the angles of kinematics.py can be sent as
they are: URDF angle = ARM_JOINT_OFFSETS + ARM_JOINT_SIGNS * LeRobot angle. The gripper stays in LeRobot's
0-100.

The driver can be used from several threads (the dashboard reads the arm while it moves): every access to
the bus holds a lock. Calibration, moves and the live joint angles are on the dashboard's Arm tab (see
control.py). The command line is only for setting up the motors:

python -m chessbot.manipulation.arm scan  # only reads: which motors answer, at which ids and baud rate, what they hold
python -m chessbot.manipulation.arm set-id 4 10  # change one motor's id, with the others connected
python -m chessbot.manipulation.arm status  # supply voltage, temperatures and positions, no calibration needed
"""

import functools
import logging
import threading
import time

import numpy as np

from chessbot import config

log = logging.getLogger(__name__)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]  # the gripper apart
GRIPPER = "gripper"
TICKS_PER_DEGREE = 4095 / 360  # as LeRobot's degrees
RATE = 50  # goals per second sent by travel
ARRIVED = 3.0  # degrees from the goal at which a joint has arrived


class Stopped(Exception):
    # Raised by travel when it is stopped before the end
    pass


def locked(method):
    # Run the method holding the bus lock
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return wrapper


class ArmDriver:

    def __init__(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot_config = SO101FollowerConfig(port=config.ARM_PORT, id=config.ARM_ID, calibration_dir=config.ARM_CALIBRATION_DIR, use_degrees=True)
        self.robot = SO101Follower(robot_config)  # loads the calibration file, if there is one
        self.bus = self.robot.bus
        self.lock = threading.RLock()
        self.calibrated = False  # the motors hold the calibration of the file: the joints can be read and moved
        self.goal = None  # last angles sent (URDF radians, gripper 0-100), None while the torque is off

    @locked
    def connect(self):
        # Open the bus with the torque off. If the arm is not calibrated only status and the calibration work
        self.bus.connect()
        self.bus.disable_torque()
        self.calibrated = bool(self.robot.calibration) and self.robot.is_calibrated
        if self.calibrated:
            self.configure()
        return self.calibrated

    def configure(self):
        # As LeRobot's SO101Follower.configure, slower, and leaving the torque off: LeRobot turns it on,
        # and the arm would jump to the last goal it was given
        from lerobot.motors.feetech import OperatingMode

        self.bus.configure_motors(acceleration=config.ARM_ACCELERATION)
        speed = int(config.ARM_SPEED * TICKS_PER_DEGREE)  # the motors take ticks per second
        for name in JOINTS + [GRIPPER]:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
            self.bus.write("P_Coefficient", name, 16)  # default 32 shakes
            self.bus.write("I_Coefficient", name, 0)
            self.bus.write("D_Coefficient", name, 32)
            self.bus.write("Goal_Velocity", name, speed, normalize=False)
        self.bus.write("Max_Torque_Limit", GRIPPER, 500)  # the gripper squeezes at half torque at most
        self.bus.write("Protection_Current", GRIPPER, 250)
        self.bus.write("Overload_Torque", GRIPPER, 25)

    @locked
    def disconnect(self):
        # Torque off and close the port: the arm falls if nothing holds it
        if self.bus.is_connected:
            self.bus.disconnect(disable_torque=True)
        self.goal = None

    # Calibration, in three steps: start, move the joints (reading read_raw), finish or cancel

    @locked
    def start_calibration(self):
        # With the arm held in the middle of its range: the motors forget their calibration and that pose
        # becomes the middle of every encoder (as LeRobot's SOFollower.calibrate)
        from lerobot.motors.feetech import OperatingMode

        self.bus.disable_torque()
        self.goal = None
        self.calibrated = False
        for name in self.bus.motors:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
        self.bus.reset_calibration()

        # Once powered the motors count past a full turn, so a joint moved across the 0 of its encoder since
        # power-up reads outside 0-4095, and its homing offset cannot be stored
        crossed = {name: position for name, position in self.read_raw().items() if not 0 <= position <= 4095}
        if crossed:
            self.cancel_calibration()
            raise RuntimeError(f"positions outside 0-4095: {crossed}. These joints crossed the 0 of their encoder since the arm was powered: "
                               "power it off and on again while it is already in the middle pose, then calibrate without moving it first")
        self.homings = self.bus.set_half_turn_homings()

    @locked
    def read_raw(self):
        # Encoder positions in ticks, also without a calibration
        return self.bus.sync_read("Present_Position", normalize=False)

    @locked
    def finish_calibration(self, mins, maxes):
        # Once every joint was moved through its whole range, from mins to maxes (ticks): save the calibration
        # in ARM_CALIBRATION_DIR and write it to the motors
        from lerobot.motors import MotorCalibration

        mins, maxes = mins | {"wrist_roll": 0}, maxes | {"wrist_roll": 4095}  # it turns freely
        self.robot.calibration = {
            name: MotorCalibration(id=motor.id, drive_mode=0, homing_offset=self.homings[name], range_min=mins[name], range_max=maxes[name])
            for name, motor in self.bus.motors.items()
        }
        self.bus.write_calibration(self.robot.calibration)
        self.robot._save_calibration()
        self.calibrated = True
        self.configure()
        log.info("Arm calibration saved to %s", self.robot.calibration_fpath)

    @locked
    def cancel_calibration(self):
        # Give the motors back the calibration of the file, if there is one
        if self.robot.calibration:
            self.bus.write_calibration(self.robot.calibration)
            self.calibrated = self.robot.is_calibrated
            if self.calibrated:
                self.configure()

    @locked
    def status(self):
        # Per motor: supply voltage (V), temperature (°C), position (ticks)
        voltage = self.bus.sync_read("Present_Voltage", normalize=False)
        temperature = self.bus.sync_read("Present_Temperature", normalize=False)
        position = self.bus.sync_read("Present_Position", normalize=False)
        return {name: {"voltage": voltage[name] / 10, "temperature": temperature[name], "position": position[name]} for name in self.bus.motors}

    def check_voltage(self):
        # Refuse to move with a supply above what the motors take
        voltages = {name: s["voltage"] for name, s in self.status().items()}
        high = {name: v for name, v in voltages.items() if v > config.ARM_MAX_VOLTAGE}
        if high:
            raise RuntimeError(f"supply voltage too high for 7.4 V motors (max {config.ARM_MAX_VOLTAGE} V): {high}")

    def to_urdf(self, name, degrees):
        return np.radians(config.ARM_JOINT_OFFSETS[name] + config.ARM_JOINT_SIGNS[name] * degrees)

    def to_lerobot(self, name, angle):
        return (np.degrees(angle) - config.ARM_JOINT_OFFSETS[name]) * config.ARM_JOINT_SIGNS[name]

    def limits(self):
        # Range of each joint in URDF radians, from the calibration: for the inverse kinematics
        ranges = {}
        for name in JOINTS:
            c = self.robot.calibration[name]
            half = (c.range_max - c.range_min) / 2 / TICKS_PER_DEGREE
            ranges[name] = tuple(sorted([self.to_urdf(name, -half), self.to_urdf(name, half)]))
        return ranges

    def gripper_travel(self):
        # Angle the gripper turns through across its calibrated range, radians
        c = self.robot.calibration[GRIPPER]
        return np.radians((c.range_max - c.range_min) / TICKS_PER_DEGREE)

    @locked
    def read(self):
        # Joint angles now, URDF radians, and the gripper 0-100
        now = self.bus.sync_read("Present_Position")
        return {name: self.to_urdf(name, now[name]) for name in JOINTS} | {GRIPPER: now[GRIPPER]}

    @locked
    def torque(self, on):
        # Torque on holds the arm where it is, off lets it be moved by hand
        if on:
            self.check_voltage()
            self.hold()  # no jump when the torque comes on
            self.bus.enable_torque()
        else:
            self.bus.disable_torque()
            self.goal = None

    @locked
    def move(self, angles):
        # Send joint angles (URDF radians, some or all joints) and/or the gripper (0-100), without waiting.
        # The motors stop at the ends of the calibrated ranges
        goal = {name: (value if name == GRIPPER else self.to_lerobot(name, value)) for name, value in angles.items()}
        self.robot.send_action({f"{name}.pos": value for name, value in goal.items()})
        self.goal = (self.goal or {}) | angles

    @locked
    def hold(self):
        # Stop where the arm is now
        here = self.bus.sync_read("Present_Position", normalize=False)
        self.bus.sync_write("Goal_Position", here, normalize=False)
        self.goal = self.read()

    def travel(self, angles, speed=config.ARM_SPEED, stop=None):
        # Move joints (not the gripper) along a straight line in joint space, all starting and stopping
        # together, the one that turns the most at speed degrees per second, and wait for them to arrive.
        # When the stop event is set the arm holds where it is and Stopped is raised. The bus is locked
        # one goal at a time, so the arm can be read meanwhile.
        # It starts from the last goal, not from where the arm is: under its weight the arm stays a little
        # below the goal, and a goal set where it is would make it sag further
        start = self.goal or self.read()
        turn = max(abs(np.degrees(angles[name] - start[name])) for name in angles)
        steps = max(1, int(turn / speed * RATE))
        begin = time.monotonic()
        for k in range(1, steps + 1):
            if stop is not None and stop.is_set():
                self.hold()
                raise Stopped()
            self.move({name: start[name] + (angles[name] - start[name]) * k / steps for name in angles})
            time.sleep(max(0.0, begin + k / RATE - time.monotonic()))

        # The weight of the arm can keep some joints short of the goal (sag): wait a little, then say so
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            here = self.read()
            short = {name: round(float(np.degrees(here[name] - angle)), 1) for name, angle in angles.items() if abs(np.degrees(here[name] - angle)) > ARRIVED}
            if not short:
                return
            time.sleep(0.02)
        log.warning("Arm short of its goal, in degrees: %s", short)


def scan():
    # Only reads, writes nothing to the motors: pings every id at every baud rate, then prints what each
    # motor holds, so that motors set up in the past can be checked before touching them
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.motors.feetech.tables import MODEL_NUMBER_TABLE

    expected = {i: name for i, name in enumerate(JOINTS + [GRIPPER], start=1)}  # the SO-101 ids
    found = FeetechMotorsBus.scan_port(config.ARM_PORT)
    if not found:
        print(f"No motor answers on {config.ARM_PORT}: check the port, the supply and the cables")
        return
    registers = ["Model_Number", "Firmware_Major_Version", "Firmware_Minor_Version", "Torque_Enable", "Present_Voltage", "Max_Voltage_Limit", "Present_Temperature", "Present_Position", "Homing_Offset", "Min_Position_Limit", "Max_Position_Limit", "Operating_Mode", "Phase"]
    for baudrate, ids in found.items():
        bus = FeetechMotorsBus(config.ARM_PORT, {f"id{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in ids})
        bus._connect(handshake=False)
        bus.set_baudrate(baudrate)
        print(f"\n{len(ids)} motors at {baudrate} baud{'' if baudrate == FeetechMotorsBus.default_baudrate else f' (LeRobot wants {FeetechMotorsBus.default_baudrate})'}")
        for i in sorted(ids):
            r = {name: bus.read(name, f"id{i}", normalize=False) for name in registers}
            model = next((m for m, n in MODEL_NUMBER_TABLE.items() if n == r["Model_Number"]), r["Model_Number"])
            print(f"id {i} ({expected.get(i, 'not an SO-101 id')}): {model}, firmware {r['Firmware_Major_Version']}.{r['Firmware_Minor_Version']}, "
                  f"torque {'ON' if r['Torque_Enable'] else 'off'}, {r['Present_Voltage'] / 10} V (limit {r['Max_Voltage_Limit'] / 10} V), {r['Present_Temperature']} °C, "
                  f"position {r['Present_Position']}, homing offset {r['Homing_Offset']}, limits {r['Min_Position_Limit']}-{r['Max_Position_Limit']}, "
                  f"mode {r['Operating_Mode']}, phase {r['Phase']:#010b}")
        bus.port_handler.closePort()
    missing = [f"{i} ({name})" for i, name in expected.items() if not any(i in ids for ids in found.values())]
    if missing:
        print(f"\nMissing: {', '.join(missing)}. Two motors with the same id can also hide each other: they answer together")


def set_id(old, new):
    # Give the motor with id old the id new, on the connected bus: refused if old does not answer or new is
    # taken, so that two motors never share an id. To swap two ids, go through a free one
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.motors.motors_bus import get_address

    if not 1 <= new <= 252:
        raise ValueError(f"id {new} out of 1-252")
    bus = FeetechMotorsBus(config.ARM_PORT, {"motor": Motor(old, "sts3215", MotorNormMode.DEGREES)})
    bus._connect(handshake=False)
    try:
        bus.set_baudrate(bus.default_baudrate)
        ids = set(bus.broadcast_ping() or {})
        if old not in ids:
            raise RuntimeError(f"no motor answers at id {old} (found {sorted(ids)})")
        if new in ids:
            raise RuntimeError(f"id {new} is already taken (found {sorted(ids)})")
        bus._disable_torque(old, "sts3215")  # also unlocks the EEPROM, where the id is kept
        bus._write(*get_address(bus.model_ctrl_table, "sts3215", "ID"), old, new)
        time.sleep(0.1)
        ids = set(bus.broadcast_ping() or {})
        if new not in ids or old in ids:
            raise RuntimeError(f"the id did not change as expected, found {sorted(ids)}")
        print(f"id {old} is now {new}. Motors on the bus: {sorted(ids)}")
    finally:
        bus.port_handler.closePort()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Set up the motors of the arm (calibration and moves are on the dashboard)")
    parser.add_argument("command", choices=["scan", "set-id", "status"])
    parser.add_argument("ids", nargs="*", type=int, help="set-id: the current id and the new one")
    args = parser.parse_args()
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "scan":
        scan()
    elif args.command == "set-id":
        if len(args.ids) != 2:
            parser.error("set-id takes the current id and the new one")
        set_id(*args.ids)
    else:
        driver = ArmDriver()
        driver.connect()
        try:
            for name, s in driver.status().items():
                print(f"{name:<14} id {driver.bus.motors[name].id}  {s['voltage']:4.1f} V  {s['temperature']:3d} °C  position {s['position']}")
            limits = driver.bus.sync_read("Max_Voltage_Limit", normalize=False)
            print(f"Voltage limits set in the motors: {sorted({v / 10 for v in limits.values()})} V")
            driver.check_voltage()
            print("Supply voltage OK")
        finally:
            driver.disconnect()
