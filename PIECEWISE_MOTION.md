# Piecewise motion in Sawyer square nut assembly

The controller runs **four motion pieces**. The 16 stage names in the
log distinguish planning, feedback checks and progress through each path.

| Piece | Path | End condition |
| ---: | --- | --- |
| 1 | Neutral → pregrasp → handle | The tool settles at the handle. Close the jaws and verify the grasp. |
| 2 | Lift → carry and rotate → align | The nut settles at pre-insertion, 12 mm above the peg. Check the fit. |
| 3 | Insert along the peg axis | The nut reaches the required depth and touches the table. Release it. |
| 4 | Withdraw vertically → clear the peg → neutral | The arm settles at neutral. Verify that the nut stayed seated. |

The lift and the transfer flow directly into the approach to the peg.
The robot verifies clearance while moving and keeps its final alignment
check before insertion. It can hold or retract if feedback indicates a
problem.

## Follow an episode

Run either command from the project root after the [environment setup](README.md#run).

```bash
python autonomous_assembly.py --seed 42 --verbose --render
python autonomous_assembly.py --seed 42 --random-pole --verbose --render
```

Omit `--render` for a headless run. Add `--episodes 5` to watch five resets.
The second command samples both peg positions once per reset and keeps
their centers at least 20 cm apart. The nut changes pose in both modes.

### All 16 stages

The two time columns give **start times in simulated seconds** from the
first episode of each command. The sampled nut poses differ because
the pegs affect which layouts pass the reset checks. The square peg
center was at $(230,100)$ mm in the fixed run and approximately
$(79.72,290.27)$ mm in the randomized run, measured in world XY. Planning
can take wall-clock time without advancing the physics clock.

| Stage | Log entry | Phase | Fixed | Random | What happens |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `initialize` | | 0.00 | 0.00 | Start at neutral, open the jaws and wait for the nut to settle on the table. |
| 2 | `plan grasp` | | 0.52 | 0.52 | Read the handle and hole frames. Preview the approach, grasp and lift. |
| 3 | `pregrasp` | 1 | 0.52 | 0.52 | Move toward the handle and rotate the wrist together. Begin slowing the lateral motion. |
| 4 | `lower to handle` | 2 | 1.64 | 4.04 | Pass the pregrasp height in motion. Descend vertically and settle with the handle between the fingers. |
| 5 | `close and verify` | | 3.12 | 5.52 | Close the jaws. Check contact on both sides and record the grasp transform. |
| 6 | `plan transfer` | | 3.52 | 5.92 | Use the verified grasp to preview the loaded path and the seat for candidate square orientations. |
| 7 | `vertical lift` | 3 | 3.52 | 5.92 | Lift straight up. Confirm the nut has left the table and cleared both pegs. |
| 8 | `transfer` | 4 | 4.76 | 7.16 | Blend into transport and turn the nut toward the chosen orientation. |
| 9 | `align` | 5 | 7.12 | 10.72 | Continue down to the hover pose, settle and check the fit. |
| 10 | `insert` | 6 | 7.96 | 11.56 | Accelerate along the peg axis, monitor force and depth, then slow near the table. |
| 11 | `release` | | 9.84 | 13.44 | Hold the arm, open the jaws and verify that the table supports the nut. |
| 12 | `withdraw vertically` | 7 | 10.40 | 14.00 | Lift the empty gripper straight up. Check actual clearance before turning. |
| 13 | `clear peg` | 8 | 11.60 | 15.20 | Curve away from the peg and begin rotating toward the neutral wrist orientation. |
| 14 | `return to neutral` | 9 | 12.80 | 16.12 | Pass the horizontal halfway point and continue on the same path. Slow to rest at neutral. |
| 15 | `verify` | | 13.96 | 17.28 | Repeat the independent seating check and call Robosuite's `_check_success()`. |
| 16 | `complete` | | 13.96 | 17.28 | Report the final result, errors and retry counts. |

[`run_episode()`](controllers/nut_assembly.py#L448) performs the reset.
[`Assembly.run()`](controllers/nut_assembly.py#L410) sequences the stages.
The times above are measurements. Changes in the wrist turn, travel distance,
joint speed limits, contact or retries can change them.

## Piece 1. Approach the handle from neutral

[`plan_grasp()`](controllers/nut_assembly.py#L192) reads the exposed part of
the handle and chooses a grasp two thirds of the way from the rim toward
the tip. The closing axis runs across the narrow side. The planner tries
different wrist pitches and rejects candidates that violate the arm's
limits, approach a singularity or cause an unexpected collision.

The pregrasp position is at least 65 mm above the grasp. When either peg
lies under the open jaws' approach, the turn is raised to keep the tips
10 mm above the peg tops. In the fixed example the target grip site was
at $(-118.58,198.86,846.84)$ mm, so the pregrasp height was 911.84 mm.

1. **Approach.** Translate and rotate together. As the wrist reaches
   the desired orientation, gradually replace the incoming velocity with
   downward velocity.
2. **Descend.** Keep the planned horizontal position and orientation
   fixed through the descent. [`approach()`](controllers/nut_assembly.py#L209)
   logs `lower to handle` when the measured gripper crosses the pregrasp
   height. Changing the log entry leaves the trajectory running.
3. **Settle.** At the end, correct any remaining pose error. The gripper
   must be within 0.6 mm and 0.008 rad of the target, and every arm joint
   must be moving slower than 0.04 rad/s.

Before closing, the controller projects the handle center onto the jaw
axis. The absolute projected offset plus the handle half-width must be
less than half the measured pad gap. Both sides must then exert at least
1 N on the handle for four consecutive samples while the nut is settled.
In the fixed example the measured forces were 14.97 N and 14.98 N.

## Piece 2. Carry the nut from the verified grasp to pre-insertion

[`transfer()`](controllers/nut_assembly.py#L280) plans the entire loaded
motion before lift-off. It tries the four equivalent rotations of the
square hole, starting with the smallest turn. Each candidate must pass
the arm preview through hover and be able to reach the seated pose.

[`carry_path()`](controllers/sawyer_motion.py#L62) computes one continuous
trajectory for the hole. The three phases use the same time axis.

1. **Lift.** Raise the hole vertically, keeping its initial orientation.
   The minimum height for sideways travel is the higher peg top plus the
   nut half-thickness and 50 mm of clearance. In this model this gives
   $950+10+50=1{,}010$ mm. The controller checks the measured height and
   verifies loss of table contact before allowing the turn.
2. **Carry and turn.** Overlap the braking of the lift with the start of
   travel toward the peg. The nut rotates during this stroke. It reaches
   a peak hole height of about 1,050 mm in the fixed example. Its path
   slopes gently back toward the clearance height as it moves across.
3. **Align.** Blend the end of travel into vertical descent. The final
   straight segment keeps the desired horizontal position and rotation
   fixed. The hole center settles at 972 mm, leaving the bottom face
   12 mm above the 950 mm peg top. Only here does the controller require
   the arm to settle and the hole to pass the alignment checks.

For each sample [`carry()`](controllers/sawyer_motion.py#L297) corrects
the planned tool pose using the change in the gripper-to-hole relationship
since closing. This accounts for small shifts as the fingers take the load.
The [transformation guide](TRANSFORMATION_MATRICES.md) explains the matrix
order. The existing grasp checks continue throughout the motion.

## Piece 3. Insert quickly and slow near the table

Before descent, the lateral error must be at most 2 mm. Both yaw and tilt
errors must be at most 0.04 rad, and the projected edge clearance must be
positive at both faces of the opening.

[`lower()`](controllers/nut_assembly.py#L305) raises the speed cap over
0.24 s to 120 mm/s. The proportional controller reduces speed as the
target approaches. For a straight, aligned descent, six times the remaining
reference distance falls below that cap in the last 20 mm. The reference
extends 0.2 mm beyond the nominal seat to establish contact.

The controller checks peg force, alignment, depth and grasp at every
control step. Release requires nut–table contact and a depth within
0.6 mm of the 130 mm exposed peg length. The measured speed over the last
40 ms before release was about 1.9 mm/s in the fixed example.
Once the jaws open, the nut must remain settled and seated without
robot contact.

## Piece 4. Return from release to neutral

[`withdraw()`](controllers/nut_assembly.py#L380) plans the return from the
actual release pose. It uses the same curve as the approach in reverse,
with the release point and neutral pose as its endpoints.

1. **Withdraw vertically.** The open gripper rises without a commanded
   sideways sweep or wrist turn. The grip site must reach the transport
   height plus the measured fingertip reach. In this model that is
   $1{,}010+13.9=1{,}023.9$ mm.
2. **Clear the peg.** The vertical reference extends a little above that
   threshold to allow for tracking lag. In the default run this extra
   distance is $180\times0.12=21.6$ mm. If the measured height is still
   too low, the controller holds the last vertical reference and checks
   again after each simulation step. Once clear, the upward velocity
   decreases while translation toward home and wrist rotation increase.
3. **Return to neutral.** The controller projects the measured horizontal
   displacement onto the direction from the release point to home. At
   halfway it logs `return to neutral`. The same sequence of joint
   references continues through that point. The last reference is Sawyer's
   neutral joint vector. Each joint must finish within 0.004 rad of neutral
   with speed at or below 0.02 rad/s.

The fixed run crossed into `clear peg` at a measured grip height of
1,027.7 mm. The gripper continued rising during the turn and reached
about 1,063.4 mm before descending gently toward its neutral height of
1,019.3 mm.

The controller repeats the seating checks after returning home. A full
success requires both these checks and Robosuite's own success condition.

## How the three blends work

### Smooth changes in velocity

[`progress()`](controllers/sawyer_motion.py#L22) integrates a cubic speed
ramp. For elapsed ramp time $t$, ramp length $r$ and $u=t/r$ between
zero and one, the speed fraction is

$$
s(u)=3u^2-2u^3.
$$

The fraction rises from zero to one. Its derivative $6u(1-u)$ vanishes
at both ends, so the acceleration joins smoothly to the constant-speed
part. The controller uses the reverse change to slow down.

During the shared ramp, the incoming velocity fades out as the outgoing
velocity grows. For incoming and outgoing velocity vectors $v_1$ and
$v_2$, the planned velocity is

$$
v(t)=(1-s(u))v_1+s(u)v_2.
$$

At the midpoint each velocity contributes half. This rounds the corner
while the tool keeps moving. For a change of direction the speed can dip
during the turn, even though neither movement requires a stop there.

### Where the vertical motion starts

[`blended_path()`](controllers/sawyer_motion.py#L33) constructs the approach
from the free-space start $F$, a point $A$ directly above the target, the
lower endpoint $L$ and the table normal $n$. The vertical stroke reaches
speed $v_d$ over the shared ramp. It travels $v_dr/2$ during that ramp.
The planner raises the corner by this amount so that the sideways motion
finishes at $A$.

$$
C=A+\tfrac12 v_d r\,n,\qquad
p(t)=F+f(t)(C-F)+g(t)(L-C).
$$

Here $f$ and $g$ are the integrated, normalized progress of the two
strokes. The second stroke starts when the first begins to brake. At the
end of the shared ramp, $f=1$, the tool is at $A$ and its remaining motion
is vertical. The wrist uses $f$ to interpolate the rotation from the free
pose to the grasp pose. For a 45 mm/s approach and a 0.24 s ramp, the
corner adjustment is 5.4 mm. The gripper does not need to visit $C$.

The same geometry, read backward, gives a vertical departure before
turning toward home. The extra lead for servo lag described in piece 4
is separate from the corner adjustment.

### How the loaded path rounds two corners

Let $H_0$ be the initial hole center. Let $U$, $B$ and $D$ be the
displacement vectors for lift, travel across the workspace and descent.
The loaded path uses three integrated progress fractions,

$$
p_H(t)=H_0+f_1(t)U+f_2(t)B+f_3(t)D.
$$

The start of $f_2$ overlaps the braking ramp of $f_1$. The start of $f_3$
overlaps the braking ramp of $f_2$. Rotation follows $f_2$. The controller
allows extra vertical travel for the first turn and raises the second
corner by half a descent ramp. At 55 mm/s and 0.24 s that adjustment
is 6.6 mm, so the straight descent begins at the clearance height.

### Joint commands and safety checks

[`plan_blend()`](controllers/sawyer_motion.py#L252) and
[`plan_carry()`](controllers/sawyer_motion.py#L279) sample the curves at
the control rate. They use a separate MuJoCo state to solve
each pose from the previous joint solution. A damped Jacobian step predicts
the new joint angles and a second step corrects the remaining error.
A candidate is rejected if the resulting pose misses the configured
position or angle tolerance.

If a joint would move too far in one command,
[`limit_joint_steps()`](controllers/sawyer_motion.py#L106) stretches the
whole path using a cubic spline with zero endpoint velocities. It checks
the resampled steps against the joint speed cap. All joints stay synchronized.
The return also checks that the solved endpoint matches neutral before
commanding the exact neutral vector.

The planner checks joint margins and predicted collisions, and rejects
poses near a singularity. Each command is checked again before execution.
Robosuite's `JOINT_POSITION` controller follows the reference using joint
feedback. [`Assembly.step()`](controllers/nut_assembly.py#L123) reads the
resulting state and checks limits, contacts and grasp stability. At 25 Hz
one control interval lasts 40 ms and contains 20 physics steps of 2 ms.

## Speed settings and measured results

[`AssemblyConfig`](controllers/nut_assembly.py#L23) sets the following
defaults. A cap constrains the reference. Actual tool speed can differ
slightly as the simulated arm tracks it.

| Motions | Setting | Speed cap | Nominal travel per 40 ms |
| --- | --- | ---: | ---: |
| 1, 3, 4, 7, 8, 9 | `free_speed` | 180 mm/s | 7.2 mm |
| 2 and grasp recovery | `approach_speed` | 45 mm/s | 1.8 mm |
| 5 | `alignment_speed` | 55 mm/s | 2.2 mm |
| 6 | `insertion_speed` | 120 mm/s | 4.8 mm |
| Retraction during recovery | `retract_speed` | 25 mm/s | 1.0 mm |
| Wrist rotation | `rotation_speed` | 1.3 rad/s | 0.052 rad |
| Each arm joint | `joint_speed` | 1.3 rad/s | 0.052 rad |

In the full-workspace fixed-peg example, the minimum speeds through the
two turns were **170.3 mm/s** and **53.9 mm/s**. Each minimum covers two
control intervals before and two after the stage change. Speed is the
distance between consecutive measured hole centers divided by the 0.04 s
control interval.

The two tables below preserve the original comparison of separate and
blended movements, recorded before the workspace expansion with the same
pickup layout in both runs (seed 42, Robosuite 1.5.2, MuJoCo 3.3.7).

| Change of direction | Separate movements | Continuous carry |
| --- | ---: | ---: |
| Lift to transport | 4.3 mm/s | 171.1 mm/s |
| Transport to final descent | 3.8 mm/s | 54.4 mm/s |

| Elapsed simulation time | Separate movements | Continuous carry |
| --- | ---: | ---: |
| Start of approach to start of closing | 2.52 s | 2.52 s |
| Verified grasp to pre-insertion | 5.24 s | 4.28 s |
| Insertion to release | 6.16 s | 1.84 s |
| Start of withdrawal to final verification | 3.88 s | 3.88 s |
| Whole fixed-peg episode | 19.28 s | 14.00 s |

In that comparison the changes saved 5.28 simulated seconds. The current
randomized example completed in 17.28 s. Other resets can take longer, especially
if a large wrist turn requires slowing the joint references.

## Recovery and intentional stops

| Observation | Controller response |
| --- | --- |
| No stable grasp within 1.5 s | `reopen`, wait for the nut to settle, `back off` to the pregrasp position and plan another approach. |
| Alignment outside tolerance, peg force above 2 N, or no insertion progress for 0.6 s | Cancel the downward reference, `retract` by 12 mm, realign at that height and retry. |
| Nut or open gripper below its clearance threshold at the end of the vertical reference | Hold the vertical target until the measured height is safe or the stage times out. |
| Lost grasp, unsafe posture, unexpected robot contact or exhausted retries | End the episode and report the failing stage and reason. |

The default allows two grasp retries and two insertion retries. A stage
has a 10 s simulation timeout and the runner has a 1,200-step episode
limit. If you reduce a speed, allow enough time for the longer path and
for settling at its endpoint.

The [headless tests](tests/test_autonomous_assembly.py) measure motion at
each join, check vertical travel and verify that a three-cycle simulated
arm delay prevents an early turn. Run them with `python -m pytest -q tests`.
For more on contacts, grip verification and recovery, see the
[assembly algorithm](ASSEMBLY_ALGORITHM.md).
