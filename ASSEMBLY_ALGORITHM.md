# How Sawyer assembles the square nut

**Sawyer grips the handle and steers the hole onto the peg.** The handle
gives the fingers something solid to squeeze while leaving the opening free
for the peg. This creates the main planning problem. Moving the gripper to
the peg would leave the hole about 66 mm off target in the example below.

The controller solves this in two steps. First it finds a grasp that Sawyer
can reach and hold. Then it measures where the gripper sits relative to the
hole. That measurement lets it turn a desired hole position and orientation
into a target for the arm.

## Follow one episode through the code

Use the [setup instructions](README.md#run) and run

```bash
python autonomous_assembly.py --seed 42 --verbose
```

Add `--render` to watch the motion. Unless stated otherwise, the measurements
below come from the first reset with the fixed peg, seed 42, Robosuite 1.5.2
and MuJoCo 3.3.7. The code uses meters, radians, seconds and newtons.
The examples use millimeters
and degrees where they make small differences easier to see.

| Start here | Responsibility |
| --- | --- |
| [`autonomous_assembly.py`](autonomous_assembly.py) | Creates one environment, runs the requested episodes and reports each result. |
| [`create_environment()`](environments/nut_assembly.py) | Selects Sawyer, the Rethink gripper and the Robosuite controllers. |
| [`Assembly.run()`](controllers/nut_assembly.py#L410) | Orders the stages and decides when to proceed, retry or stop. |
| [`Workspace` and `Pose`](controllers/assembly_geometry.py) | Read the scene, transform coordinates, measure contact and check geometric fit. |
| [`SawyerArm`](controllers/sawyer_motion.py) | Converts tool poses into small, checked changes in joint targets. |

The state machine is a sequence of method calls. `enter()` records the
current stage and simulation time. Each movement checks feedback until
its completion conditions hold or a time limit expires. The loops in
`pick_up()` and `insert()` handle retries.

The [piecewise motion guide](PIECEWISE_MOTION.md) shows all 16 stages,
including the three blended paths. Here are the measured transition times
for the first fixed-peg episode. They can change with each reset.

| Simulated time | Stage entered | What allowed the transition |
| ---: | --- | --- |
| 0.00 s | [Initialize](#1-establish-a-reliable-starting-pose) | New reset |
| 0.52 s | [Plan grasp](#2-find-the-handle-and-choose-a-grasp) | Jaws open, nut settled on the table |
| 0.52 s | Pregrasp | Approach and lift passed the preview |
| 1.64 s | [Lower to handle](#3-turn-a-pose-into-physical-motion) | Tool crossed the pregrasp height in motion |
| 3.12 s | [Close and verify](#4-confirm-the-grasp-and-lift-vertically) | Handle between the fingers |
| 3.52 s | [Plan transfer](#5-convert-a-hole-target-into-a-gripper-target) | Stable contact on both sides |
| 3.52 s | Vertical lift | The loaded path and seat passed the preview |
| 4.76 s | Transfer | Nut clear of the table and pegs, still rising |
| 7.12 s | [Align](#6-choose-a-square-orientation-and-check-the-fit) | The path turned down toward hover |
| 7.96 s | [Insert](#7-insert-detect-a-problem-and-recover) | Lateral offset, yaw, tilt and edge clearance all acceptable |
| 9.84 s | [Release](#8-release-return-home-and-verify) | Table contact at the required depth |
| 10.40 s | Withdraw vertically | Open jaws and independently seated nut |
| 11.60 s | Clear peg | Vertical stroke finished and measured height was safe |
| 12.80 s | Return to neutral | Tool crossed the horizontal halfway point in motion |
| 13.96 s | Verify | Joint positions and speeds within tolerance |
| 13.96 s | Complete | Independent seating and Robosuite checks passed |

## 1. Establish a reliable starting pose

[`run_episode()`](controllers/nut_assembly.py#L448) resets the simulation.
Autonomous mode disables arm initialization noise. Sawyer starts at the
model's `robot.init_qpos`, which is `[0, -1.18, 0, 2.18, 0, 0.57, -1.57]`
radians in this installation. The seed initializes the random sequence once,
so later resets can still change the nut's position and rotation.

The nut initially falls onto the table. In the example its hole center
started at a height of **890 mm** and settled near **830 mm**. Planning a
grasp immediately after reset would put the fingers about 60 mm too high.

[`wait_for_open()`](controllers/nut_assembly.py#L177) commands the jaws
open and requires four consecutive readings with all of the following true.

- The inner pad gap exceeds the handle width by more than 18 mm.
- The table touches the nut and the robot has no contact with it.
- Nut speed is below 5 mm/s and angular speed is below 0.05 rad/s.

The same check later confirms that the nut can rest on the table after
release. The arm must also start within 0.004 rad of neutral on every joint.

### Sampling the workspace

[`WorkspaceNutAssemblySquare`](environments/nut_assembly.py#L55) sets the
nut sampler's X and Y limits from the tabletop dimensions. With the
80 × 80 cm table it proposes hole centers from −40 to +40 cm on each
axis, with yaw sampled over a full turn. It rejects a pose if a wall or
the handle comes within 5 mm of an edge. At the target it checks the same
footprint for each candidate quarter-turn. A handle near the edge can
point back toward the table center.

By default both pegs stay at their original positions. Run
`python autonomous_assembly.py --random-pole --episodes 3 --seed 42`
to move both of them at each reset. The sampler subtracts each peg's
half-width or radius and a 5 mm margin from the table limits. It requires
at least 200 mm between peg centers and 150 mm from the starting hole
center to either peg. The square peg is the target. The round peg is an
obstacle. Both remain upright and stationary throughout the episode.

[`reachable_layout()`](controllers/nut_assembly.py#L470) previews an
upright grasp, the closest in-bounds square orientation, insertion and
withdrawal. It uses 120 ms samples in a separate MuJoCo state with the
nut at resting height. A failed preview triggers another layout proposal.
After 100 failed layouts the reset raises `RandomizationError`. The real
nut still falls and settles, and the controller plans again from measured
poses at the control rate. Reachability checks bias the accepted positions
toward feasible layouts.

The nut and peg samplers get separate random streams each episode. Reuse
both the seed and the mode to replay the same layouts. A change in peg
locations can cause a different nut proposal to pass. In the first random
episode above, the square peg was at `[79.7, 290.3]` mm and the round
peg at `[67.1, 32.4]` mm relative to the table center.

## 2. Find the handle and choose a grasp

A MuJoCo *site* is a named coordinate frame attached to a body. A *geom*
describes a shape. [`Workspace`](controllers/assembly_geometry.py#L85)
uses the nut's `center_site` for the opening and `handle_site` to identify
the nearest handle collision box. It transforms the other four boxes into
the hole frame to measure the inner walls, outer rim and thickness.
Working in the nut's own axes makes the calculation independent of its
rotation on the table.

### Where should the fingers close?

In this top view the handle extends along the nut's local X axis. The
distances are measured from the hole center. MuJoCo stores box sizes as
half-lengths.

```text
                                               finger
                                                 ↓
hole center        outer rim    handle site    grasp     handle tip
     0 ───────────── 43.75 ─────── 54 ─────── 67.42 ───── 79.25 mm
                                                 ↑
                                               finger
```

The handle box overlaps the rim. The planner in
[`grasp_poses()`](controllers/assembly_geometry.py#L193) chooses a point
two thirds of the way along the exposed portion. This leaves room for the
wrist housing beside the peg during insertion.

```text
handle tip = 54 + 25.25 = 79.25 mm
grasp reach = 43.75 + (79.25 − 43.75) × 2/3 = 67.42 mm
```

The tool site sits 13.9 mm above the fingertips in the upright grasp.
The handle is 20 mm thick. The planner aims for 7 mm of finger overlap
from the top, putting the tips 3 mm above the handle midplane and the
tool site 16.9 mm above it. The steepest inward tilt reduces the planned
overlap to 5 mm for extra wrist clearance.

### Which way should the gripper face?

The Rethink grip site's X axis runs between the jaws and its Z axis points
toward the tips. The planner aligns X with the handle's narrow direction
and points Z down. It chooses the sign of X using the current pad positions
so the wrist can avoid an unnecessary half-turn.

It tries an upright grasp first, then several pitches about the closing
axis. This keeps the jaws squeezing across the handle while changing the
arm posture. For each candidate it previews a continuous approach and
checks the lift from the solved grasp joints. The final vertical descent
is at least 65 mm. When either peg lies under the swept path of the open
jaws, [`pregrasp()`](controllers/assembly_geometry.py#L267) raises the
turn so that the fingertips clear the peg tops by 10 mm.

## 3. Turn a pose into physical motion

[`SawyerArm.plan_blend()`](controllers/sawyer_motion.py#L252) samples
the approach and the return as continuous trajectories. Each joins two
strokes by overlapping their acceleration and braking ramps. The approach
finishes turning the wrist before the final straight descent. The return
follows the same curve construction in reverse, starting at the release
pose. [`plan_carry()`](controllers/sawyer_motion.py#L279) joins three
strokes from grasp to pre-insertion. It checks the entire loaded path
before lift-off. Each command is checked again before execution.

For the other motions, [`SawyerArm.track()`](controllers/sawyer_motion.py#L213)
computes a joint reference from the current target on every control step.
[`Assembly.step()`](controllers/nut_assembly.py#L123) sends the reference
through `env.step()` as eight values, seven absolute joint angles followed
by a jaw command. Robosuite's `JOINT_POSITION` controller uses the
difference between the requested and measured angles to compute motor
torques. Its damping term resists joint velocity. `GRIP` drives the
fingers. MuJoCo resolves motion, friction and contact. The nut moves
through these contacts.

At 25 Hz one command covers 40 ms of simulated time, or 20 physics steps
of 2 ms each in this model. After the step, `sim.forward()` refreshes poses
and forces. The controller checks the measured joints, collisions and grasp.
The optional viewer sleep only controls playback speed.

### Why use a Jacobian?

The task specifies where the tool should go. The motors act at the joints.
The Jacobian `J` describes how small changes in joint angles move and
rotate the grip site at the current posture. The following steps describe
`track()`. The three blends use the same damped inverse to solve successive
sampled poses, with a correction for nonlinear motion at each sample.

1. Evaluate the current joint reference in a separate MuJoCo data copy.
   Compute the translation error and the rotation vector that would turn
   the predicted tool orientation into the target orientation.
2. Multiply each error by six and cap the resulting speeds. The angular
   limit is 1.3 rad/s. The linear limit depends on the stage. The caps
   ramp up over 0.24 s. Smaller errors produce slower commands near the
   target.
3. [`_increment()`](controllers/sawyer_motion.py#L177) combines the two
   velocities into a six-component vector `v`. It solves the damped
   least-squares equations below for the joint velocity `q_dot`.

```text
(J Jᵀ + 0.01² I) y = v
q_dot = Jᵀ y
next joint reference = current reference + scaled q_dot × 0.04 s
```

Here `Jᵀ` is the transpose of the Jacobian, `I` is the identity matrix and
`y` is an intermediate vector. Damping limits amplification when the arm
can barely move in a requested direction. If any joint would exceed
1.3 rad/s, the code scales all joint velocities together to preserve the
direction of motion.

| Motion | Linear speed cap | Maximum reference travel per 40 ms |
| --- | ---: | ---: |
| Free motion, lift and transfer | 180 mm/s | 7.2 mm |
| Descent to handle | 45 mm/s | 1.8 mm |
| Fine alignment | 55 mm/s | 2.2 mm |
| Insertion | 120 mm/s | 4.8 mm |
| Retraction | 25 mm/s | 1.0 mm |

For ordinary moves, [`move()`](controllers/nut_assembly.py#L168) checks the
**measured** tool or hole pose. It advances when position error is below
0.6 mm, orientation error is below 0.008 rad and the fastest joint is
moving below 0.04 rad/s. Insertion uses its own contact and depth checks.

### What does the preview protect against?

[`reachable()`](controllers/sawyer_motion.py#L206) tries candidate joint
positions in a separate `MjData`. It preserves a 0.06 rad margin inside
the model's joint limits. The base and link 0 collision shapes touch even
at neutral. Their simulated friction locks the base joint. The assembly
environment excludes contact between these two adjacent bodies when
building the model, so all seven joints can contribute to the motion.
The return uses the redundant degree of freedom to ease the arm back to
the neutral joint configuration while following the tool path.

Near a singularity, a small tool motion can demand very large joint
changes. The planner rejects candidates whose smallest Jacobian singular
value falls below 0.0525. During execution the cutoff is 0.035. The extra
planning margin allows for differences between preview and execution.

The preview checks sampled arm poses for contact. It allows intended
finger-to-handle contact. During transport the
preview leaves the nut at its measured position and ignores arm contact
with that stationary copy. Clearance above both pegs, live contact checks
and measured hole alignment protect the carried nut. The preview cannot
predict slips or forces during transport.

## 4. Confirm the grasp and lift vertically

[`pick_up()`](controllers/nut_assembly.py#L240) blends the approach into
the descent with the jaws open. Before closing, it projects the offset between
the handle and the grip site onto the jaw axis. Both sides of the handle
must fit inside the open pads.

```text
absolute offset along jaw axis + handle half-width < half the pad gap
```

In the example the handle was 31.75 mm wide and the pad gap was about
58 mm after initialization. That left roughly 13 mm per side when centered.

A `+1` command closes the Rethink gripper and `-1` opens it. The gripper
model increments its actuator targets with each command. To confirm
physical contact, [`contacts()`](controllers/assembly_geometry.py#L233)
calls `mj_contactForce` and sums the normal forces on the handle separately
for each finger. Both sums must reach 1 N while the nut remains settled
for four consecutive samples. Seed 42 produced **14.97 N on the left and
14.98 N on the right** when the grasp was accepted.

Once the grasp is stable, the controller plans the lift, transfer and
alignment as one motion. [`carry_to_hover()`](controllers/nut_assembly.py#L257)
starts with a vertical lift. Before any sideways command the nut must
leave the table and its hole must reach the taller peg top plus half the
nut thickness plus 50 mm of clearance. In the example that threshold is
`950 + 10 + 50 = 1,010 mm`. If the load lags, the controller holds the
vertical target until the height check passes or the stage times out.

The sideways stroke starts while the nut is still rising. Its braking
ramp overlaps the final descent. The controller settles at pre-insertion
and checks alignment before moving along the peg.

## 5. Convert a hole target into a gripper target

A `Pose` contains a position `p` and a rotation matrix `R`. For a pose
read from the simulator, the columns of `R` are the frame's local X, Y and
Z axes expressed in world coordinates. Call the hole frame `H` and the
gripper frame `G`.

[`Pose.relative_to()`](controllers/assembly_geometry.py#L24) answers the
question “Where is the gripper as seen from the hole?” Subtracting the
positions gives the offset in world axes. Multiplying by the transpose
of the hole rotation expresses it in the nut's axes.

```text
offset = R_Hᵀ (p_G − p_H)
relative rotation = R_Hᵀ R_G
```

[`tool_target()`](controllers/nut_assembly.py#L154) uses `Pose.compose()` to
apply that relationship to the desired hole pose. The offset rotates with
the nut, which matters whenever the handle changes direction.

```text
desired grip position = desired hole position + desired hole rotation × offset
desired grip rotation = desired hole rotation × relative rotation
```

### A worked example from seed 42

At pre-insertion the measured gripper offset in the hole frame was
approximately `[66.10, −0.05, 15.92]` mm. The planner chose a 90° rotation
about world Z. This maps the offset `[x, y, z]` to `[−y, x, z]`.

```text
desired seated hole center     [230.00, 100.00, 830.00] mm
rotated gripper offset       + [  0.05,  66.10,  15.92] mm
desired grip site              [230.05, 166.10, 845.92] mm
```

Adding the original offset directly along world X would miss the peg.
This is why the code keeps both translation and rotation.

Two measurements serve different purposes. `close()` saves the original
grasp as a reference for detecting slip. During the continuous motion,
[`carry()`](controllers/sawyer_motion.py#L297) applies the change from that
grasp to the current one at each planned tool pose. During insertion
`tool_target()` directly composes the current grasp with the desired hole
pose. Both calculations compensate for small shifts under load.
[`check_grasp()`](controllers/nut_assembly.py#L112) stops the episode if
either finger loses the required force, the relative position
changes by more than 6 mm or the relative angle changes by more than
0.08 rad.

## 6. Choose a square orientation and check the fit

[`_read_pegs()`](controllers/assembly_geometry.py#L114) reads the square peg
frame from its collision box. The peg's local Z axis gives the insertion
axis. Its top is one box half-length above its center. Intersecting this
axis with the table gives the exposed length and the seated target.

A square fits in four orientations separated by 90°. `square_orientations()`
generates those rotations in the peg frame, sorts them by the turn needed
from the current hole orientation, and lets the planner try each one. For
example, a hole at 88° to the peg needs only a 2° turn to reach 90°.
[`transfer()`](controllers/nut_assembly.py#L280) accepts the first orientation
that keeps the nut on the table and lets the arm follow the blended
path and reach the seated pose.

### Heights for the example model

| Feature | World height | How it is obtained |
| --- | ---: | --- |
| Table surface | 820 mm | `table_top` site |
| Peg top | 950 mm | Peg center at 850 mm plus 100 mm half-length |
| Seated hole center | 830 mm | Table surface plus 10 mm nut half-thickness |
| Initial alignment target | 972 mm | Peg top plus 10 mm half-thickness and 12 mm hover gap |

[`square_alignment()`](controllers/assembly_geometry.py#L45) evaluates the
following conditions before descent and at every insertion step.

| Measurement | Meaning | Required value |
| --- | --- | ---: |
| Lateral error | Distance from the hole center to the peg axis | ≤ 2 mm |
| Yaw error | Angular difference from the nearest quarter-turn | ≤ 0.04 rad |
| Tilt | Angle between the hole and peg axes | ≤ 0.04 rad |
| Edge clearance | Smallest remaining gap at either face of the hole | > 0 mm |

The opening is 45.5 mm wide and the peg is 32 mm wide. Perfect centering
and orientation leave `(45.5 − 32) / 2 = 6.75 mm` of clearance on each
side. Rotation brings a corner closer to a wall. Tilt can make a peg clear
the upper face and catch the lower face.

To account for both effects, the code expresses the peg in the hole frame
and projects its four long edges to the two faces of the opening. It
subtracts the occupied extent and center offset from each opening
half-width, then takes the smallest gap. At the start of insertion the
example had **0.087 mm lateral error and 6.67 mm edge clearance**.

## 7. Insert, detect a problem and recover

[`lower()`](controllers/nut_assembly.py#L305) keeps the desired horizontal
position and orientation fixed while advancing along the peg axis. The
speed ramps up to 120 mm/s. In the last 20 mm of reference travel, the
proportional controller progressively slows the tool for seating.
It estimates depth from the hole center projected onto that axis.

```text
depth = peg half-length − hole center Z in peg coordinates + nut half-thickness
```

For an aligned nut, zero means that the lower face has reached the peg
tip. At the planned hover, depth is −12 mm. Full seating in this model
means 130 mm, the exposed length of the peg. The final reference extends
0.2 mm past the ideal seat to establish contact despite tracking error.
Descent ends when the table touches the nut and the measured depth is
within 0.6 mm of the target.

### Which failures get a retry?

| Observation | Response |
| --- | --- |
| No stable grasp within 1.5 s | Reopen, wait for the nut to settle, back away and plan another grasp. |
| Failed alignment, summed nut-to-peg normal force above 2 N, or stalled depth | Stop descending, retract, correct the hole pose and try insertion again. |
| Lost grasp during motion, unexpected arm contact, unsafe joint posture or exhausted plans | End the episode and report the stage and reason. |

A stall means depth failed to advance by more than 0.6 mm in 0.6 s at
the default settings. The controller uses the smaller of the seat
tolerance and one full-speed insertion step so it can detect progress
during the slower final approach.
The peg force excludes the forces from squeezing the handle. A firm grasp
can therefore coexist with almost zero insertion resistance.

[`insert()`](controllers/nut_assembly.py#L336) resets the reference to the
measured arm joints to cancel the previous downward target. It retracts
12 mm along the peg axis at up to 25 mm/s, keeps the hole orientation, then
recenters and reorients at that raised height. It checks the fit again
before resuming descent. Grasp and insertion each allow two retries
after the first attempt.

## 8. Release, return home and verify

[`withdraw()`](controllers/nut_assembly.py#L380) holds the measured joint
pose while opening the fingers. `verify_seat()` requires table support,
no robot contact, open jaws, a settled nut, acceptable alignment and full
seating depth. It also requires the peg to pass through the full thickness
of the nut. The check runs after release and again after returning home.

The arm first rises vertically. It checks that the measured grip site is
at least the transport height plus the fingertip reach before commanding
sideways motion. If the arm lags, it holds the vertical target until it
clears the peg. Then the upward movement blends into the trip home.
The controller logs the halfway point without stopping or starting a new
trajectory. The final joint reference is neutral. The measured joints must
finish within 0.004 rad of neutral and at or below 0.02 rad/s.

Robosuite 1.5.2 checks the nut body's proximity to the peg, its height
and its distance from the gripper. These checks alone can accept a nut
that is near the peg without confirming that the peg passes through the
opening. `EpisodeResult.task_success` records `env._check_success()`.
`EpisodeResult.success` requires the full sequence, geometric checks and
Robosuite's check to pass.

The seed-42 run finished in **349 steps (13.96 simulated seconds)** with
0.087 mm final lateral error, 0.01° yaw error and a maximum joint error of
0.00090 rad. The offset changed slightly after release, which illustrates
why the controller measures it again.

## Tuning and testing

[`AssemblyConfig`](controllers/nut_assembly.py#L23) defines the speeds,
tolerances, force thresholds and time limits. The
[configuration example](README.md#configure-and-test) shows how to pass
overrides to `run_episode()`. Three settings interact with timing.

- **Speed and timeout.** The nominal descent covers 142 mm. At 120 mm/s it
  needs at least 1.18 s. At 10 mm/s it needs at least 14.2 s, longer than
  the default 10 s stage timeout. Allow extra time for the speed ramp and
  final approach.
- **Control rate and step size.** The CLI uses 25 Hz. A speed of 120 mm/s
  permits a 4.8 mm reference step. At 50 Hz the same speed permits 2.4 mm.
  Four stable samples also take half as much time at 50 Hz.
- **Episode budget.** The CLI's `--horizon 1200` permits 48 simulated seconds
  at 25 Hz, including retries. `EpisodeResult.state` and `reason` identify
  where a failure occurred.

Run `python -m pytest -q tests` to exercise the
[simulation tests](tests/test_autonomous_assembly.py).
They cover square symmetry and fit, randomized resets, reproducible peg
positions, peg separation, table edges, seating on the moved peg, an
approach over the round peg, a 165° grasp, a forced
missed grasp followed by a simulated force spike, a biased tool command
with measured lateral drift, and a short episode horizon.
All feedback here comes from simulation. Hardware would need its own pose
estimation, calibration and force validation.
