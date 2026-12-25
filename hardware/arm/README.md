# Arm model

`arm.xml` (MJCF) is the only description of the arm: the kinematics, the 3D view of the dashboard and the simulation all read it. The meshes in `meshes/` are in millimetres.

```bash
python -m mujoco.viewer --mjcf hardware/arm/arm.xml
```

## How it works

A screw raises a carriage with the whole arm on it. The three joints on the carriage turn around vertical axes, so their motors never carry the weight of the arm. The hand hangs from the last one, with the camera in the middle of three fingers.

One motor opens the three fingers together: it turns the finger carrier under a fixed cam, whose spiral slots push the fingers outwards. The camera turns with the fingers.

## Frames

The base frame is on the board plane, under the shoulder axis. z points up, x and y are those of the board (x from file a to h, y from rank 1 to 8). Lengths are in metres, angles in degrees.

With all the joints at 0 the arm is stretched towards -y with the fingertips closed on the board. All the bodies have their origin at the height of the fingertips, on their joint axis, and the links point along their x axis.

| Joint | Range | Motor | |
|---|---|---|---|
| `lift` | 0 to 57.1 mm | 1 | height of the fingertips above the board, up to where the carriage touches the cap |
| `shoulder` | -94.3 to 123.2 | 2 | counterclockwise from above, as the elbow and the wrist |
| `elbow` | -35.5 to 167 | 3 | |
| `wrist` | -104.4 to 109.1 | 4 | |
| `gripper` | 0 to 60 | 5 | 0 is closed, with the fingertips 6.2 mm from the axis of the hand. They move out by 0.1 mm per degree |

The ranges are the mechanical stops, found by intersecting the meshes. The axes of shoulder, elbow, wrist and hand are 115.07, 134.38 and 60 mm apart.

## Limits of the design

- **Unreachable squares:** a7 and a8 are too close to the shoulder.
- **Low lift:** the fingertips rise 57 mm at most, so a piece held 27 mm from its base is carried 29 mm above the board and hits any taller piece on its way.

## What was changed from the CAD export

- Only the arm was kept, with one body per moving link, and the joints and the actuators were added.
- The export flips the parts whose Euler angles have y at ±90 degrees (the gimbal lock): they were put back in place.
- The masses are those of the CAD, except for the motors (55 g instead of 266, they were solid steel) and the screw (it weighed nothing).
- `coupler.stl` and `screw.stl` were simplified.
- The screw does not turn in the model. In the CAD it has an M8 thread, so the lead of the real one must be measured (`ARM_LIFT_LEAD` in `chessbot/config.py`).
