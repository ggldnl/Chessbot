# Arm model

The arm as built, for inverse kinematics and simulation: `arm.urdf` and `arm.xml` (MJCF) describe the same arm, with the meshes in `meshes/`. The wrist camera is not modelled yet.

```bash
python -m mujoco.viewer --mjcf hardware/arm/arm.xml
```

## Frames

The base frame has its origin at the bottom of the base, on the shoulder pan axis: z points up, x points forward (where the arm reaches with the pan at 0), y to its left. Lengths are in metres, angles in radians.

With every joint at 0 the arm is folded, with the gripper hanging in front of the base: this is the zero position of the motors.

The shoulder lift, elbow flex and wrist flex axes are parallel to y, so for a given pan the grip point moves in a vertical plane, 14.35 mm to the side of the pan axis.

## Joints

| Joint | Range (degrees) | |
|---|---|---|
| `shoulder_pan` | -90 to 90 | around z |
| `shoulder_lift` | -180 to 0 | |
| `elbow_flex` | 0 to 180 | |
| `wrist_flex` | -90 to 90 | |
| `wrist_roll` | 0 to 180 | around the axis of the gripper |
| `gripper` | -15 to 20 | positive closes: the fingertips touch at about 10, beyond that the gripper squeezes. At -15 they are about 16 mm apart |

The names are the ones LeRobot uses for the motors of the SO-101.

## Grip point

`grip` (a site in the MJCF, a link in the URDF) is the point where a piece is held: on the wrist roll axis, 3 mm above the fingertips, so rolling the wrist does not move it.

One finger is fixed and the other closes against it, so where a held piece sits depends on its size: its axis is on the closing line, r - 3.6 mm from `grip` towards the moving finger, r being the radius of the piece where it is gripped.
