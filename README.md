# Autonomous Sawyer nut assembly

Run Robosuite's `NutAssemblySquare` with Sawyer and the Rethink parallel jaws.
The runner uses MuJoCo state and contact forces. It requires no cameras,
keyboard input, or trained policy.

## Run

From the repository root, use the existing Python 3.11 environment with
Robosuite 1.5.2, MuJoCo 3.3.7, NumPy and SciPy. If your shell loads ROS,
clear its Python paths for the simulation.

```bash
conda activate mujoco_env
unset PYTHONPATH PYTHONHOME
python autonomous_assembly.py --render --verbose --seed 42
```

With `--render`, all episodes share one MuJoCo window running at
approximately simulation speed. Your camera angle, pan and zoom carry
over between episodes. Each reset returns Sawyer to neutral and samples
the next nut pose, keeping both pegs fixed by default. The window closes
when the run ends.

Omit `--render` for headless execution.

```bash
python autonomous_assembly.py --episodes 10 --seed 42
```

Add `--random-pole` (alias `--random-peg`) to move **both pegs** at every
reset. Sawyer assembles the nut on the square peg and avoids the round
peg. The summary prints `peg_xy` and `round_peg_xy` in meters.

```bash
python autonomous_assembly.py --random-pole --render --episodes 3 --seed 42
```

The sampler draws positions across the 80 × 80 cm tabletop in all four
quadrants. The nut can rotate through 360°. The pegs keep their original
heights and orientations and stay still during each episode.

- Peg centers stay at least **20 cm apart**.
- The nut hole starts at least **15 cm from either peg center**.
- The pegs and the nut, including its handle at pickup and seating, need
  5 mm of table edge clearance.

Sawyer previews the motion at reset and resamples layouts that fail the
geometry or reachability checks. Some parts of the table admit fewer
poses. Reuse the seed and peg mode to replay a sequence. Changing modes
can change which nut placements pass. In Python, use
`create_environment(..., autonomous=True, random_pole=True)`.

By default the runner performs one episode at 25 Hz with a 1,200-step
limit. Use `--horizon` to change the limit. The process exits with status
1 if any episode fails. Verbose output includes the stage, measured poses,
grasp forces, alignment errors and insertion depth.

## How the controller works

1. Reset at Sawyer's neutral joints, open the fingers and wait for the nut
   to settle. Read the handle and hole sites, collision boxes, table and
   both pegs from the active model.
2. Plan a grasp on the exposed handle. Test wrist pitches about the jaw
   axis in a separate MuJoCo data copy. Reject joint limits, poorly
   conditioned poses and predicted arm collisions.
3. Blend the approach and wrist turn into the final vertical descent.
   Settle at the handle and require sustained contact on both sides
   before lifting. Check the grasp transform and clearance while carrying.
4. Choose a reachable square orientation and preview the loaded path.
   Blend the vertical lift, transfer and descent into one motion ending
   12 mm above the peg. Check the hole's alignment and edge clearance.
5. Insert at up to 120 mm/s (4.8 mm per control step at 25 Hz), slowing
   near the table. Excess peg force, lost alignment or stalled depth
   triggers a slower retraction, realignment and a bounded retry.
6. Release at table contact and check independent support. Withdraw
   vertically, verify clearance and curve back to neutral in one motion.
   Success requires a settled, seated nut, an open gripper with no nut
   contact, neutral joints and Robosuite's task check.

The [piecewise motion guide](PIECEWISE_MOTION.md) maps all 16 log entries
to four motion pieces, explains the three blends and compares
measured speeds at the joins. See the [assembly algorithm](ASSEMBLY_ALGORITHM.md)
for feedback checks and the [transformation matrices](TRANSFORMATION_MATRICES.md)
for the geometry.

`controllers/sawyer_motion.py` uses all seven joints for damped Jacobian
inverse kinematics. The environment excludes the tangent contact between
the adjacent base and first link that otherwise locks the base joint.
The table, pegs, nut and other robot collisions stay active. Only Robosuite's
`JOINT_POSITION` and `GRIP` controllers move the simulated robot.
The existing interactive scripts keep their original controller settings.

## Configure and test

`AssemblyConfig` in `controllers/nut_assembly.py` sets motion speeds, force
limits, tolerances, stage timeouts and retry counts. For example, to lower
the insertion speed and allow a longer insertion, use

```python
from controllers.nut_assembly import AssemblyConfig, run_episode
from environments.nut_assembly import create_environment

config = AssemblyConfig(insertion_speed=0.015, stage_timeout=15.0)
env = create_environment(
    render=False, camera_obs=False, autonomous=True,
    control_freq=25, horizon=1200, seed=42,
)
try:
    result = run_episode(env, config)
    print(result)
finally:
    env.close()
```

Run the headless geometry, simulation and recovery tests with
`python -m pytest -q tests`.
