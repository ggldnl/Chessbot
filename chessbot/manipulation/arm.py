"""
Driver of the real arm, a thin layer over LeRobot's SO-101 follower.

The calibration is LeRobot's, as in the SO-101 guide: hold the arm in the middle of its range, then move
every joint through its whole range. Power the arm already in the middle pose: the motors count past a
full turn once powered, and a joint that crossed the 0 of its encoder on the way cannot be calibrated. LeRobot reads the joints in degrees, 0 in the middle of the range
swept by hand (for wrist_roll, which turns freely, the pose held at the start), and the gripper from 0 to
100 across its range. The motors stop at the ends of the swept ranges, which can be wider than half a turn.

Here the joints are given in radians as in the URDF, so that the angles of kinematics.py can be sent as
they are: URDF angle = ARM_JOINT_OFFSETS + ARM_JOINT_SIGNS * LeRobot angle. The gripper stays in LeRobot's
0-100.

python -m chessbot.manipulation.arm scan  # only reads: which motors answer, at which ids and baud rate, what they hold
python -m chessbot.manipulation.arm set-id 4 10  # change one motor's id, with the others connected
python -m chessbot.manipulation.arm status  # supply voltage, temperatures and positions, no calibration needed
python -m chessbot.manipulation.arm calibrate
python -m chessbot.manipulation.arm watch --viewer  # torque off: move the arm by hand and see the angles
"""

import logging
import time

import numpy as np

from chessbot import config

log = logging.getLogger(__name__)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]  # the gripper apart
GRIPPER = "gripper"
TICKS_PER_DEGREE = 4095 / 360  # as LeRobot's degrees


class ArmDriver:

    def __init__(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot_config = SO101FollowerConfig(port=config.ARM_PORT, id=config.ARM_ID, calibration_dir=config.ARM_CALIBRATION_DIR, use_degrees=True)
        self.robot = SO101Follower(robot_config)
        self.bus = self.robot.bus

    def connect(self, calibrated=True):
        # Open the bus with the torque off. calibrated=False skips the calibration, only for status and calibrate
        if not calibrated:
            self.bus.connect()
            self.bus.disable_torque()
            return
        if not self.robot.calibration:
            raise RuntimeError(f"no calibration in {self.robot.calibration_fpath}: run python -m chessbot.manipulation.arm calibrate")
        self.bus.connect()
        self.bus.disable_torque()
        if not self.robot.is_calibrated:
            self.disconnect()
            raise RuntimeError("the motors hold a different calibration than the file: calibrate again")
        self.configure()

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

    def disconnect(self):
        # Torque off and close the port: the arm falls if nothing holds it
        if self.bus.is_connected:
            self.bus.disconnect(disable_torque=True)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()

    def calibrate(self):
        # LeRobot's SO-101 calibration (SOFollower.calibrate), saved in ARM_CALIBRATION_DIR and written to the
        # motors, with a check: once powered the motors count past a full turn, so a joint moved across the 0
        # of its encoder since power-up reads outside 0-4095, and its homing offset cannot be stored
        from lerobot.motors import MotorCalibration
        from lerobot.motors.feetech import OperatingMode

        bus = self.bus
        bus.disable_torque()
        for name in bus.motors:
            bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
        bus.reset_calibration()
        input("Hold the arm in the middle of its range, wrist_roll at its URDF zero, and press ENTER...")
        here = bus.sync_read("Present_Position", normalize=False)
        crossed = {name: position for name, position in here.items() if not 0 <= position <= 4095}
        if crossed:
            raise RuntimeError(f"positions outside 0-4095: {crossed}. These joints crossed the 0 of their encoder since the arm was powered: "
                               "power it off and on again while it is already in the middle pose, then calibrate without moving it first")
        homings = bus.set_half_turn_homings()
        print("Move every joint except wrist_roll through its whole range, up to the mechanical stops, one at a time: only its row must change. ENTER when done")
        mins, maxes = bus.record_ranges_of_motion([name for name in bus.motors if name != "wrist_roll"])
        mins["wrist_roll"], maxes["wrist_roll"] = 0, 4095  # it turns freely
        self.robot.calibration = {
            name: MotorCalibration(id=motor.id, drive_mode=0, homing_offset=homings[name], range_min=mins[name], range_max=maxes[name])
            for name, motor in bus.motors.items()
        }
        bus.write_calibration(self.robot.calibration)
        self.robot._save_calibration()
        print(f"Calibration saved to {self.robot.calibration_fpath}")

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

    def read(self):
        # Joint angles now, URDF radians, and the gripper 0-100
        now = self.bus.sync_read("Present_Position")
        return {name: self.to_urdf(name, now[name]) for name in JOINTS} | {GRIPPER: now[GRIPPER]}

    def torque(self, on):
        # Torque on holds the arm where it is, off lets it be moved by hand
        if on:
            self.check_voltage()
            here = self.bus.sync_read("Present_Position", normalize=False)
            self.bus.sync_write("Goal_Position", here, normalize=False)  # no jump when the torque comes on
            self.bus.enable_torque()
        else:
            self.bus.disable_torque()

    def move(self, angles, wait=True, tolerance=2.0, timeout=10):
        # Send joint angles (URDF radians, some or all joints) and/or the gripper (0-100). The motors stop
        # at the ends of the calibrated ranges. With wait, return once every joint is within tolerance
        # degrees (gripper: points), or after timeout seconds
        goal = {name: (value if name == GRIPPER else self.to_lerobot(name, value)) for name, value in angles.items()}
        self.robot.send_action({f"{name}.pos": value for name, value in goal.items()})
        if not wait:
            return
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            here = self.bus.sync_read("Present_Position", list(goal))
            if all(abs(here[name] - value) <= tolerance for name, value in goal.items()):
                return
            time.sleep(0.02)
        log.warning("move not reached in %s s: %s", timeout, self.read())


def board_square(point):
    # Square under a point of the arm base frame, None if off the board (inverse of kinematics.square_point)
    import chess
    from chessbot.manipulation.kinematics import rotation

    yaw = np.radians(config.ARM_YAW)
    x, y = rotation([0, 0, 1], yaw)[:2, :2] @ point[:2] + config.ARM_POSITION
    file, rank = int(np.floor(x / config.SQUARE_SIZE + 4)), int(np.floor(y / config.SQUARE_SIZE + 4))
    return chess.square_name(chess.square(file, rank)) if 0 <= file < 8 and 0 <= rank < 8 else None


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


def watch(driver, viewer=False):
    # Torque off: print the joint angles and where the grip point is, optionally mirrored in MuJoCo (PC only)
    from chessbot.manipulation.kinematics import Arm

    arm = Arm()
    driver.torque(False)
    sim = None
    if viewer:
        import mujoco
        import mujoco.viewer

        model = mujoco.MjModel.from_xml_path("hardware/arm/arm.xml")
        data = mujoco.MjData(model)
        sim = mujoco.viewer.launch_passive(model, data)
        low, high = model.joint(GRIPPER).range
        if config.ARM_JOINT_SIGNS[GRIPPER] < 0:
            low, high = high, low
    print("Torque off, move the arm by hand. Ctrl+C to stop")
    try:
        while sim is None or sim.is_running():
            angles = driver.read()
            grip = arm.grip_position(angles)
            joints = " ".join(f"{name}={np.degrees(angles[name]):6.1f}" for name in JOINTS)
            print(f"\r{joints} gripper={angles[GRIPPER]:5.1f}%  grip=({grip[0]:.3f}, {grip[1]:.3f}, {grip[2]:.3f}) m over {board_square(grip) or '-'}   ", end="", flush=True)
            if sim is not None:
                for name in JOINTS:
                    data.qpos[model.joint(name).qposadr[0]] = angles[name]
                data.qpos[model.joint(GRIPPER).qposadr[0]] = low + (high - low) * angles[GRIPPER] / 100  # across the model's range
                mujoco.mj_forward(model, data)
                sim.sync()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if sim is not None:
            sim.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test the arm")
    parser.add_argument("command", choices=["scan", "set-id", "status", "calibrate", "watch"])
    parser.add_argument("ids", nargs="*", type=int, help="set-id: the current id and the new one")
    parser.add_argument("--viewer", action="store_true", help="watch: mirror the arm in the MuJoCo viewer (PC only)")
    args = parser.parse_args()
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.command == "scan":
        scan()
        raise SystemExit
    if args.command == "set-id":
        if len(args.ids) != 2:
            parser.error("set-id takes the current id and the new one")
        set_id(*args.ids)
        raise SystemExit
    driver = ArmDriver()
    driver.connect(calibrated=args.command == "watch")
    try:
        if args.command == "status":
            for name, s in driver.status().items():
                print(f"{name:<14} id {driver.bus.motors[name].id}  {s['voltage']:4.1f} V  {s['temperature']:3d} °C  position {s['position']}")
            limits = driver.bus.sync_read("Max_Voltage_Limit", normalize=False)
            print(f"Voltage limits set in the motors: {sorted({v / 10 for v in limits.values()})} V")
            driver.check_voltage()
            print("Supply voltage OK")
        elif args.command == "calibrate":
            driver.calibrate()
        else:
            watch(driver, args.viewer)
    finally:
        driver.disconnect()
