# Transformation matrices for Sawyer square nut assembly

Sawyer holds the nut by its handle. The peg must pass through the hole, so
the controller has to find **where the gripper should be when the hole is
in the right place**. The calculation in
[`Assembly.tool_target()`](controllers/nut_assembly.py#L154) is

$$
\boxed{T_{WG}^{*} = T_{WH}^{*}\underbrace{T_{WH}^{-1}T_{WG}}_{T_{HG}}}
$$

Read the right side from right to left. Take the current gripper pose,
express it in the current hole frame, then place that same grasp at the
desired hole pose. A star marks a target. In the worked example, the hole
needs to reach world $y=100$ mm while the gripper needs to reach about
$y=166.10$ mm.

- [Frames and matrix operations](#1-frames-and-matrix-operations)
- [From the hole to the handle](#2-from-the-hole-to-the-handle)
- [From the handle to a grasp](#3-from-the-handle-to-a-grasp)
- [The measured grasp](#4-the-measured-grasp)
- [From the peg to a target hole pose](#5-from-the-peg-to-a-target-hole-pose)
- [Worked matrix multiplication](#6-worked-matrix-multiplication)
- [Alignment and insertion feedback](#7-alignment-and-insertion-feedback)
- [From a tool target to joint motion](#8-from-a-tool-target-to-joint-motion)
- [Sawyer forward kinematics](#9-sawyer-forward-kinematics)

## 1. Frames and matrix operations

$T_{ij}$ maps coordinates **from frame $j$ into frame $i$**. Equivalently,
it is the pose of $j$ as seen from $i$. All vectors are columns unless
explicitly stated. Distances are in meters and angles in radians. Examples
also use millimeters and degrees.

| Frame | Origin in the simulation | Meaning of the axes |
| --- | --- | --- |
| $W$ | MuJoCo world | Common reference for all measurements |
| $S$ | `table_top` site | $+z_S$ is the upward table normal |
| $H$ | `SquareNut_center_site` | Center of the opening, $+x_H$ toward the handle, $+z_H$ through the top face |
| $A$ | `SquareNut_handle_site` | $x_A$ along the handle, $y_A$ across its narrow dimension |
| $G$ | `gripper0_right_grip_site` | $x_G$ along jaw travel, $+z_G$ toward the fingertips |
| $P$ | Square peg collision box center | $x_P,y_P$ parallel to its edges, $+z_P$ toward the top |

[`Pose.read()`](controllers/assembly_geometry.py#L18) copies MuJoCo's
`xpos` into `pos` and reshapes `xmat` into a $3\times3$ matrix `rot`.
They are the two blocks of a homogeneous transform. The controller keeps
the blocks separate. The $4\times4$ form below makes each multiplication
explicit.

$$
T_{ij} =
\begin{bmatrix} R_{ij} & p_{ij} \\ 0_{1\times3} & 1 \end{bmatrix}
=
\begin{bmatrix}
r_{11}&r_{12}&r_{13}&p_x\\
r_{21}&r_{22}&r_{23}&p_y\\
r_{31}&r_{32}&r_{33}&p_z\\
0&0&0&1
\end{bmatrix}
$$

The three columns of $R_{ij}$ give the $x,y,z$ axes of $j$ expressed
in $i$. The vector $p_{ij}$ is the origin of $j$ expressed in $i$. A point
$q$ has a final coordinate of 1. A direction $v$ has a final coordinate
of 0, so translating a frame leaves its directions unchanged.

$$
T_{ij}\begin{bmatrix}q_j\\1\end{bmatrix}
=\begin{bmatrix}R_{ij}q_j+p_{ij}\\1\end{bmatrix},
\qquad
T_{ij}\begin{bmatrix}v_j\\0\end{bmatrix}
=\begin{bmatrix}R_{ij}v_j\\0\end{bmatrix}
$$

### Composition and inverse

[`Pose.compose()`](controllers/assembly_geometry.py#L29) chains two poses.
The inner frame labels match. Rotate the local offset into the parent frame
before adding the parent translation.

$$
T_{ik}=T_{ij}T_{jk}=
\begin{bmatrix}
R_{ij}R_{jk} & p_{ij}+R_{ij}p_{jk}\\
0&1
\end{bmatrix}
$$

A rotation satisfies $R^TR=I$ and $\det R=1$. To reverse a transform,
subtract the origin and rotate back. Transposing the rotation alone would
leave the translation in the wrong frame.

$$
T_{ji}=T_{ij}^{-1}=
\begin{bmatrix}
R_{ij}^{T} & -R_{ij}^{T}p_{ij}\\
0&1
\end{bmatrix}
$$

[`Pose.relative_to()`](controllers/assembly_geometry.py#L24) combines both
operations. Given two world poses, `grip.relative_to(hole)` returns

$$
T_{HG}=T_{WH}^{-1}T_{WG}
=\begin{bmatrix}
R_{WH}^T R_{WG} & R_{WH}^T(p_{WG}-p_{WH})\\
0&1
\end{bmatrix}.
$$

### World and local offsets

Write a pure translation as $D(d)=\begin{bmatrix}I_3&d\\0&1\end{bmatrix}$.
For the world poses used here, [`Pose.shifted(d)`](controllers/assembly_geometry.py#L21)
adds a **world** vector. Multiplication order determines the frame of $d$.

$$
\begin{aligned}
D(d)T_{WG} &\ \Rightarrow\ p_{WG}+d &&\text{world offset}\\
T_{WG}D(d) &\ \Rightarrow\ p_{WG}+R_{WG}d &&\text{gripper offset}
\end{aligned}
$$

With the jaws pointing down, $+z_W$ raises the tool and $+z_G$ pushes it
toward the table. This is why the pregrasp uses the table normal.

## 2. From the hole to the handle

[`Workspace._read_nut()`](controllers/assembly_geometry.py#L93) reads the
two sites directly. For this square nut, their measured relationship is

$$
T_{HA}=T_{WH}^{-1}T_{WA}=
\begin{bmatrix}
1&0&0&0.054\\
0&1&0&0\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}.
$$

The handle center is 54 mm along the hole's local $x$ axis. It rotates
with the nut. For example, at 0.52 s in the fixed-peg run with seed 42, the
nut had settled at a yaw of about $67.35^\circ$. Rounded to six decimals,

$$
T_{WH}\approx
\begin{bmatrix}
0.385047&-0.922897&0.000001&-0.144539\\
0.922897&0.385047&0.000003&0.136636\\
-0.000004&0&1&0.829936\\
0&0&0&1
\end{bmatrix}.
$$

Multiplying $T_{WH}T_{HA}$ gives the handle origin

$$
p_{WA}=p_{WH}+0.054\,R_{WH}e_x
\approx\begin{bmatrix}-0.123747\\0.186473\\0.829936\end{bmatrix}.
$$

Here $e_x,e_y,e_z$ are the three unit coordinate vectors. The offset has
both a world $x$ and a world $y$ component because the nut has rotated.

The same inverse transform locates the four wall boxes around the hole.
For wall center $c_i$ in world coordinates, its local center is
$b_i=R_{WH}^T(c_i-p_{WH})$. The NumPy code stores one center per **row**,
so it writes the equivalent `(centers - hole.pos) @ hole.rot`. For each
horizontal axis $j$, the inner half-width is
$o_j=\max_i(|b_{i,j}|-s_{i,j})$, where $s_i$ is the wall's box half-size.
The outer rim on the handle side is $\max_i(b_{i,x}+s_{i,x})$.

| Measured dimension | Value |
| --- | ---: |
| Opening half-widths $o_x,o_y$ | 22.75 mm each |
| Nut half-thickness $h$ | 10 mm |
| Positive $x_H$ rim position | 43.75 mm |
| Handle half-length along $x_A$ | 25.25 mm |
| Handle half-width along $y_A$ | 15.875 mm |

The dimensions come from the collision geometry at reset. The wall
calculation assumes the four boxes are aligned with the hole frame, as
they are in this model.

## 3. From the handle to a grasp

[`Workspace.grasp_poses()`](controllers/assembly_geometry.py#L193)
chooses a point on the exposed handle, builds the gripper axes and tries
reachable wrist orientations. Write $x_A=R_{WA}e_x$, $y_A=R_{WA}e_y$ and
$z_A=R_{WA}e_z$ for the handle directions in world coordinates.

### Position the fingertips

The outer handle tip is $54+25.25=79.25$ mm from the hole center.
The grasp is two thirds of the way from the rim to that tip, leaving
space between the wrist and the peg.

$$
r=43.75+\tfrac{2}{3}(79.25-43.75)=67.417\ \text{mm}
$$

The grip site lies behind the finger ends. The code projects the left
finger geometry onto $z_G$ and includes the box half-length to measure
the reach $\ell=13.9$ mm. With table normal $n=R_{WS}e_z$ and overlap
factor $f$, the grip site target is

$$
p_{WG}^{\mathrm{grasp}}=p_{WH}+r x_A+
\bigl(\ell+(1-f)h\bigr)n.
$$

For $f=0.7$, the grip site sits 16.9 mm above the hole center. With
vertical fingers, the tips reach 3 mm above the center, overlapping the
upper 7 mm of the handle. The steeper inward pitch below $-0.18$ rad
uses $f=0.5$ to give the wrist more room.

### Orient the jaws

Let $d$ be the vector from the left pad center to the right pad center.
Choose $s=+1$ when $d^Ty_A\geq0$, otherwise $s=-1$. Either sign puts
the closing axis across the handle. Choosing the nearer direction avoids
an unnecessary half-turn.

$$
x_G=s\,y_A,\qquad z_G=-z_A,\qquad y_G=z_G\times x_G
$$

Stack the three world directions as columns. The cross product gives a
right-handed frame.

$$
R_{\mathrm{upright}}=[\,x_G\ \ y_G\ \ z_G\,]=R_{WA}
\begin{bmatrix}
0&s&0\\
s&0&0\\
0&0&-1
\end{bmatrix}
$$

To try a different wrist pitch $\beta$ while keeping the closing axis
parallel to $y_A$, the code rotates about $b=y_A$ in world coordinates.
The matrix below is the Rodrigues form of `Rotation.from_rotvec(beta * b)`.

$$
[b]_\times=
\begin{bmatrix}
0&-b_z&b_y\\
b_z&0&-b_x\\
-b_y&b_x&0
\end{bmatrix},
\qquad
Q(b,\beta)=I_3+\sin\beta\,[b]_\times+(1-\cos\beta)[b]_\times^2
$$

$$
T_{WG}^{\mathrm{grasp}}=
\begin{bmatrix}
Q(b,\beta)R_{\mathrm{upright}} & p_{WG}^{\mathrm{grasp}}\\
0&1
\end{bmatrix}
$$

Only the orientation block is rotated. The grip site stays at the chosen
grasp point for that height. For seed 42, the first reachable choice
was $s=+1,\ \beta=0$.

$$
T_{WG}^{\mathrm{grasp}}\approx
\begin{bmatrix}
-0.922897&0.385047&-0.000001&-0.118581\\
0.385047&0.922897&-0.000003&0.198855\\
0&-0.000004&-1&0.846836\\
0&0&0&1
\end{bmatrix}
$$

[`Assembly.plan_grasp()`](controllers/nut_assembly.py#L192) previews
a continuous approach. The pregrasp pose
$D(g_p n)T_{WG}^{\mathrm{grasp}}$ marks the start of the straight
vertical segment. The nominal gap $g_p$ is 0.065 m. If the approach
passes over a peg, the planner increases it as needed for 10 mm of
fingertip clearance. The tool passes through it in motion and settles at
$T_{WG}^{\mathrm{grasp}}$. The initial lift preview checks the pose
$D((c-n^Tp_{WH})n)T_{WG}^{\mathrm{grasp}}$, where $c$ is the higher
peg top projected onto $n$, plus $h$ and 50 mm of clearance.

Before closing, [`pick_up()`](controllers/nut_assembly.py#L240) projects
the measured handle center onto the actual jaw axis. With open gap $g$
and handle half-width $w$, both edges must fit between the pads.

$$
\left|(R_{WG}e_x)^T(p_{WA}-p_{WG})\right|+w<g/2
$$

## 4. The measured grasp

The jaw test checks geometry. [`Assembly.close()`](controllers/nut_assembly.py#L220)
then requires at least 1 N of normal force on each side of the handle
and a settled nut for four consecutive samples. It records
$T_{HG}^{0}=T_{WH}^{-1}T_{WG}$ at that instant. After lifting, the controller
also checks that the nut cleared the table and reached the planned height.

During transport, [`check_grasp()`](controllers/nut_assembly.py#L112)
compares each fresh $T_{HG}$ with that reference. For two rotations, define
the angle between them by

$$
\theta(R_1,R_2)=\arccos\!\left(
\operatorname{clip}\!\left(
\frac{\operatorname{tr}(R_1^T R_2)-1}{2},-1,1\right)\right).
$$

This is equivalent to the rotation magnitude used by `Pose.angle_to()`.
Loss of bilateral contact, $\|p_{HG}-p_{HG}^{0}\|>0.006$ m or
$\theta(R_{HG}^{0},R_{HG})>0.08$ rad stops the motion.

The controller uses the **live** transform for steering, so small shifts
under load are included. In the fixed-peg example the measured $x_H$
offset changed from 67.42 mm after closing to 66.10 mm at pre-insertion.
Using the original offset alone would introduce about 1.32 mm of error
along that axis.

[`plan_carry()`](controllers/sawyer_motion.py#L279) uses the grasp at
closure $T_{HG}^0$ to preview the entire path. For each joint sample,
[`carry()`](controllers/sawyer_motion.py#L297) corrects its nominal tool
pose using the live grasp,

$$
T_{WG}^{*}=
\underbrace{T_{WH}^{*}T_{HG}^0}_{\text{planned tool pose}}
\underbrace{(T_{HG}^0)^{-1}T_{HG}}_{\text{grasp correction}}
=T_{WH}^{*}T_{HG}.
$$

The controller applies the correction through the damped Jacobian
inverse and limits the joint step. The correction is the identity if
the grasp is unchanged.

## 5. From the peg to a target hole pose

[`Workspace._read_pegs()`](controllers/assembly_geometry.py#L114) reads
$T_{WP}$ from the square peg's collision geometry and the table plane from
$T_{WS}$. For the default environment,

$$
T_{WP}=
\begin{bmatrix}
1&0&0&0.23\\
0&1&0&0.10\\
0&0&1&0.85\\
0&0&0&1
\end{bmatrix},
\qquad
T_{WS}=
\begin{bmatrix}
1&0&0&0\\
0&1&0&0\\
0&0&1&0.82\\
0&0&0&1
\end{bmatrix}.
$$

With [`--random-pole`](environments/nut_assembly.py#L134), reset samples
both peg centers relative to the table center. Heights, sizes and
orientations stay fixed. On the first seed-42 reset the square target
was at $(0.079716,\ 0.290274,\ 0.850000)^T$ m and the round obstacle
at $(0.067055,\ 0.032357,\ 0.850000)^T$ m. The planner uses both
positions for clearance and the square peg frame for insertion.

For each peg pair the sampler requires $\|p_{1,xy}-p_{2,xy}\|\ge0.20$ m
and $\|p_{WH,xy}-p_{i,xy}\|\ge0.15$ m at pickup for each peg $i$.
It also checks the nut footprint at pickup and seating. Each collision
box has center $b$ and half-sizes $s$ in hole coordinates, with axes
parallel to the hole frame. Its world center is $p_{WH}+R_{WH}b$ and its
axis-aligned half-extents are $|R_{WH}|s$, using elementwise absolute
values. Both horizontal bounds must lie at least 5 mm inside the table.

### Find the seated height

The peg half-sizes are $(b_x,b_y,L)=(0.016,0.016,0.100)$ m. Its axis is
$a=R_{WP}e_z$ and its top is $t=p_{WP}+La$. The top lies 100 mm above
the box center. Part of the box extends below the tabletop.

Starting at the top, follow $t-\lambda a$ until it meets the plane
$n^T(q-p_{WS})=0$. Solving for $\lambda$ gives the usable insertion
depth $d_s$. Place the hole center one half-thickness above that intersection
along the peg axis.

$$
d_s=\frac{n^T(t-p_{WS})}{n^Ta},
\qquad
p_{\mathrm{seat}}=t-(d_s-h)a
$$

For the vertical peg, the top is at $z=0.950$ m, $d_s=0.130$ m, and the
seated center is at $z=0.830$ m. The nut's bottom face is then at
$z=0.820$ m, level with the tabletop.

### Choose a square orientation

A square fits after any whole quarter-turn about the peg's local $z$ axis.
[`square_orientations()`](controllers/assembly_geometry.py#L67) generates

$$
R_z(\phi)=
\begin{bmatrix}
\cos\phi&-\sin\phi&0\\
\sin\phi& \cos\phi&0\\
0&0&1
\end{bmatrix},
\qquad R_k=R_{WP}R_z(k\pi/2),\quad k\in\{0,1,2,3\}.
$$

Right multiplication keeps the turn in peg coordinates. The code sorts by
$\theta(R_{WH},R_k)$. [`transfer()`](controllers/nut_assembly.py#L280)
uses the first candidate that fits on the table and passes the carry
and seat previews. The handle can point in four directions, so an equivalent
hole orientation can give a very different wrist position.

$$
T_{WH}^{\mathrm{seat}}=
\begin{bmatrix}R_k&p_{\mathrm{seat}}\\0&1\end{bmatrix}
$$

| Desired hole pose | Transform | Fixed-peg target $z$ |
| --- | --- | ---: |
| Start of straight descent above the peg | $D((c-n^Tp_{\mathrm{seat}})n)T_{WH}^{\mathrm{seat}}$ | 1.010 m |
| Hover with the bottom face 12 mm above the peg | $D((d_s+0.012)a)T_{WH}^{\mathrm{seat}}$ | 0.972 m |
| Nominal seated pose | $T_{WH}^{\mathrm{seat}}$ | 0.830 m |
| Descent command with 0.2 mm allowance | $D(-0.0002a)T_{WH}^{\mathrm{seat}}$ | 0.8298 m |

The small downward allowance lets the controller establish physical
contact. The [insertion checks](#7-alignment-and-insertion-feedback)
decide when to stop.

## 6. Worked matrix multiplication

At 7.96 s in the fixed-peg run, Sawyer had reached the pre-insertion
hover above the peg. Both measurements below are from the **same simulation
step**. Values are rounded for display.

$$
T_{WH}\approx
\begin{bmatrix}
-0.000326&-1&0.000307&0.229926\\
1&-0.000326&-0.000127&0.100046\\
0.000127&0.000307&1&0.972305\\
0&0&0&1
\end{bmatrix}
$$

$$
T_{WG}\approx
\begin{bmatrix}
-0.999959&0.009083&-0.000308&0.229964\\
0.009083&0.999959&-0.000278&0.166143\\
0.000305&-0.000280&-1&0.988229\\
0&0&0&1
\end{bmatrix}
$$

**Step 1. Express the tool in hole coordinates.** Subtract the hole origin,
rotate that difference by $R_{WH}^T$ and apply the same rotation to the
gripper axes.

$$
T_{HG}=T_{WH}^{-1}T_{WG}\approx
\begin{bmatrix}
0.009410&0.999956&-0.000405&0.066099\\
0.999956&-0.009410&0&-0.000055\\
-0.000003&-0.000405&-1&0.015916\\
0&0&0&1
\end{bmatrix}
$$

**Step 2. Place that grasp at the desired hole pose.** Expanding the
product into rotation and translation gives

$$
R_{WG}^{*}=R_{WH}^{*}R_{HG},\qquad
p_{WG}^{*}=p_{WH}^{*}+R_{WH}^{*}p_{HG}.
$$

The planner chose $k=1$ in this run. With $R_{WH}^{*}=R_z(\pi/2)$, the
nominal seat gives the following gripper target.

$$
T_{WG}^{*}=
\underbrace{\begin{bmatrix}
0&-1&0&0.230000\\
1&0&0&0.100000\\
0&0&1&0.830000\\
0&0&0&1
\end{bmatrix}}_{T_{WH}^{\mathrm{seat}}}
T_{HG}
\approx
\begin{bmatrix}
-0.999956&0.009410&0&0.230055\\
0.009410&0.999956&-0.000405&0.166099\\
-0.000003&-0.000405&-1&0.845916\\
0&0&0&1
\end{bmatrix}.
$$

This predicts the tool pose for that snapshot of the grasp. During
insertion, the robot recomputes the tool target on each tracking step.
The two lines in `Assembly.tool_target()` are

```python
tool_in_hole = self.scene.grip.relative_to(self.scene.hole)
return hole_target.compose(tool_in_hole)
```

**Step 3. Check the direction of the transform.** Given the tool target,
recover the intended hole pose using $T_{WG}^{*}T_{HG}^{-1}=T_{WH}^{*}$.
The inverse $T_{HG}^{-1}=T_{GH}$ gives the hole pose in the gripper frame.

### How the quarter-turn changes the target

For $k=1$ the target position is $p_{WG}^{*}=p_{\mathrm{seat}}+R_kp_{HG}$.
The offset rotates with the hole.

$$
R_z(\pi/2)p_{HG}\approx
\begin{bmatrix}
0&-1&0\\1&0&0\\0&0&1
\end{bmatrix}
\begin{bmatrix}0.066099\\-0.000055\\0.015916\end{bmatrix}
=
\begin{bmatrix}0.000055\\0.066099\\0.015916\end{bmatrix}
$$

The gripper target becomes approximately $(0.230055,0.166099,0.845916)^T$
m and its rotation becomes $R_z(\pi/2)R_{HG}$. The hole stays at
$(0.230,0.100,0.830)^T$ m. This illustrates why adding a
fixed world offset would fail when the nut turns.

## 7. Alignment and insertion feedback

[`square_alignment()`](controllers/assembly_geometry.py#L45) asks two
different geometric questions. Each one is simplest in a different frame.

| Question | Transform | Quantities used |
| --- | --- | --- |
| Where is the hole along and across the peg? | $T_{PH}=T_{WP}^{-1}T_{WH}$ | Lateral error and insertion depth |
| How does the peg fit inside the opening? | $T_{HP}=T_{WH}^{-1}T_{WP}$ | Yaw, tilt and edge clearance |

### Position and depth in the peg frame

Only the translation of $T_{PH}$ is needed. Let
$u=R_{WP}^T(p_{WH}-p_{WP})$. Then

$$
e_{\mathrm{lat}}=\sqrt{u_x^2+u_y^2},
\qquad d=L-u_z+h.
$$

The depth measures the distance from the peg top to the nominal bottom
face along the peg axis. At ideal hover $d=-12$ mm. At first entry
$d=0$. At the intended seat $d=130$ mm. The formula uses the aligned
half-thickness $h$, so tilt is checked separately.

### Orientation in the hole frame

Write $R=R_{HP}$ and $p=p_{HP}$. Let $v=Re_z$ be the peg axis as seen
from the hole. Using one-based matrix indices,

$$
\begin{aligned}
e_{\mathrm{tilt}}&=\arccos(\operatorname{clip}(v_z,-1,1)),\\
\psi&=\operatorname{atan2}(R_{21},R_{11}),\\
e_{\mathrm{yaw}}&=\left|((\psi+\pi/4)\bmod(\pi/2))-\pi/4\right|.
\end{aligned}
$$

The first column gives the projected peg $x$ axis. The modulo operation
measures the distance to the nearest equivalent square orientation.
For example, an $89^\circ$ yaw difference gives $1^\circ$ of error.

### Clearance at both faces of the hole

Even a centered peg can catch a corner. The controller intersects lines
through the peg's four corners, parallel to its axis, with the two planes
$z_H=\pm h$. It can check the projected fit while the nut is still above
the peg.

Let $q=(q_x,q_y)^T$ be a point in the peg cross-section, with
$|q_x|\le b_x$ and $|q_y|\le b_y$. Partition $R$ into blocks. Here
$B$ is $2\times2$, $r^T$ is the first two entries of the last row, and
$w$ is distance along the peg axis from the box center.

$$
\begin{bmatrix}x_H\\y_H\\z_H\end{bmatrix}
=
p+
\begin{bmatrix}B&v_{xy}\\r^T&v_z\end{bmatrix}
\begin{bmatrix}q\\w\end{bmatrix}
$$

For a face at height $z$, solve $w=(z-p_z-r^Tq)/v_z$ and substitute
it into the first two rows. If $v_z\le0$, the controller rejects the fit.

$$
\begin{aligned}
m&=v_{xy}/v_z, &
c_0&=p_{xy}-m p_z, &
F&=B-mr^T,\\
\begin{bmatrix}x_H\\y_H\end{bmatrix}
&=c_0+Fq+m z.
\end{aligned}
$$

$F$ is the two-dimensional matrix called `section` in the code.
The outer product $mr^T$ accounts for the tilt. Taking elementwise
absolute values finds the worst excursion over every corner and both
faces simultaneously.

$$
\begin{aligned}
E &= |F|\begin{bmatrix}b_x\\b_y\end{bmatrix}+|m|h,\\
\gamma &= \min_{j\in\{x,y\}}\left(o_j-|c_{0,j}|-E_j\right).
\end{aligned}
$$

For a perfectly centered, parallel and unrotated peg, $F=I_2$ and
$\gamma=22.75-16=6.75$ mm per side. A positive $\gamma$ means all
projected edges fit. The default [alignment guard](controllers/nut_assembly.py#L298)
also requires $e_{\mathrm{lat}}\le2$ mm and both angular errors
$\le0.04$ rad.

### From geometric fit to physical seating

| Fixed-peg measurement | Hover at 7.96 s | End of descent at 9.84 s |
| --- | ---: | ---: |
| Lateral error | 0.087 mm | 0.056 mm |
| Yaw error | 0.0187° | 0.0027° |
| Tilt error | 0.0191° | 0.0191° |
| Minimum clearance | 6.667 mm | 6.698 mm |
| Depth | −12.305 mm | 130.014 mm |
| Nut touching the table | No | Yes |

[`Assembly.lower()`](controllers/nut_assembly.py#L305) stops successfully
when $|d_s-d|<0.6$ mm **and** MuJoCo reports a contact pair between a nut
collision shape and `table_collision`. This contact comes from
[`Workspace.contacts()`](controllers/assembly_geometry.py#L233). A pose
estimate alone cannot establish that the table supports the nut.

If alignment is lost, the peg force exceeds 2 N or progress stalls,
[`insert()`](controllers/nut_assembly.py#L336) retracts using
$T_{WH}^{\mathrm{raised}}=D(0.012a)T_{WH}$. It then projects the raised
position onto the desired insertion line,

$$
p_{\mathrm{retry}}=p_{\mathrm{seat}}+
aa^T(p_{\mathrm{raised}}-p_{\mathrm{seat}}).
$$

The projection $aa^T$ preserves height along the unit peg axis and removes
lateral error. The target restores the chosen rotation $R_k$. There are
up to two retries by default. Loss of the grasp stops the episode.

After release, [`verify_seat()`](controllers/nut_assembly.py#L366) repeats
the geometry and table checks, requires $d>2h$, open jaws, a settled nut
and no robot contact. After returning home the controller repeats the
check and requires Robosuite's `_check_success()`.

## 8. From a tool target to joint motion

[`SawyerArm._evaluate()`](controllers/sawyer_motion.py#L156) runs MuJoCo
forward kinematics on a copy of the state at the current joint **reference**.
Call the resulting tool pose $(R_r,p_r)$ and the desired tool pose
$(R_*,p_*)$. The state machine checks progress using the measured poses
in the live simulation.

[`pose_error()`](controllers/sawyer_motion.py#L101) forms the world-frame
errors

$$
\Delta p=p_*-p_r,\qquad
\Delta R=R_*R_r^T,\qquad
\omega_e=\operatorname{rotvec}(\Delta R).
$$

The rotation vector points along the correction axis and its length is the
angle in radians. Multiplication order matters because the correction acts
on the left, $\Delta R\,R_r=R_*$. This gives the world coordinates needed
by the angular Jacobian. For the scalar angle check in section 4, the
axis direction is immaterial.

MuJoCo's `mj_jacSite` provides the linear and angular velocity rows for the
grip site. The environment excludes tangent contact between the adjacent
base and first link so the base can turn. The planner selects columns
`j0` through `j6`. This $6\times7$ Jacobian maps joint **rates** to
tool **velocities**.

$$
J=\begin{bmatrix}J_{\mathrm{linear}}\\J_{\mathrm{angular}}\end{bmatrix},
\qquad
\begin{bmatrix}\dot p\\\omega\end{bmatrix}=J\dot q
$$

For ordinary moves, [`_increment()`](controllers/sawyer_motion.py#L177)
forms the desired velocity $v$. It stacks $6\Delta p$ and $6\omega_e$, each limited
by its ramped speed cap. Damped least squares gives a joint rate. The code
solves the linear system with `np.linalg.solve`.

$$
\dot q=J^T(JJ^T+0.01^2I_6)^{-1}v,\qquad
q_{\mathrm{next}}=q_r+
\frac{\Delta t\,\dot q}{\max(1,\|\dot q\|_\infty/v_{\mathrm{joint}})}
$$

At 25 Hz, $\Delta t=0.04$ s. The default joint speed cap is 1.3 rad/s.
The preview checks joint limits, collisions and the smallest singular
value of $J$ before accepting the next reference. Robosuite's
`JOINT_POSITION` controller receives absolute joint angles.

The [three continuous paths](PIECEWISE_MOTION.md) use the same inverse
with pose increments. [`blended_path()`](controllers/sawyer_motion.py#L33)
samples positions and rotations along the approach. With $R_f$ the free
orientation, $R_g$ the grasp orientation and $f$ the free stroke's
progress from zero to one, the interpolated rotation is

$$
R(f)=\exp\!\left(f\,[\operatorname{rotvec}(R_g R_f^T)]_\times\right)R_f.
$$

At $f=1$ the rotation stays at $R_g$ through the straight descent.
[`_solve_path()`](controllers/sawyer_motion.py#L223) uses the pose error
to predict each joint sample and corrects it once at the new posture.
The controller stretches the path in time if any joint step exceeds
the speed cap.

After release, [`withdraw()`](controllers/nut_assembly.py#L380) uses the
curve in reverse, with the measured release pose and neutral pose as
endpoints. It checks the measured grip height against $c+\ell$ before
turning away. The horizontal halfway point is a progress marker along
the continuous path to neutral.

With seven joints and six tool coordinates, reaching the neutral tool
pose alone leaves a degree of freedom. During the return the first
inverse kinematics step adds a joint bias $b_i=w_i(q_{\rm neutral}-q_i)$
and subtracts its predicted tool motion from the desired pose increment
$\delta$. With $J^\#=J^T(JJ^T+0.01^2I_6)^{-1}$ the step becomes

$$
\Delta q=b_i+J^\#(\delta-Jb_i).
$$

The weight is zero through the vertical withdrawal. For normalized time
$u$ along the remaining path, the fraction of posture change left is
$r(u)=(1-u)^2(1+2u)$. The controller uses
$w_i=1-r(u_i)/r(u_{i-1})$ and corrects the tool pose again after the
step. The final joint target must match neutral within 0.004 rad.

## 9. Sawyer forward kinematics

MuJoCo supplies $T_{WG}$ directly. To reproduce that matrix by hand, use
the chain of link poses below from the compiled Sawyer and Rethink model.
Each row describes the **child pose in its parent frame**. The seven hinge
axes in this model are local $+z$, their anchor offsets are zero, and their
joint reference angles are zero.

For translation $t_i$, fixed rotation $C_i$ and joint angle $q_i$, one link
contributes

$$
M_i(q_i)=
\begin{bmatrix}C_i&t_i\\0&1\end{bmatrix}
\begin{bmatrix}R_z(q_i)&0\\0&1\end{bmatrix}
=
\begin{bmatrix}C_iR_z(q_i)&t_i\\0&1\end{bmatrix}.
$$

Use $q_i=0$ for a fixed row. Starting from the world, multiply in table
order.

$$
T_{WG}=M_{\mathrm{base}}M_{\mathrm{arm}}\,
M_0M_1\cdots M_6 M_{\mathrm{hand}}M_{\mathrm{gripper}}
M_{\mathrm{eef}}M_{\mathrm{site}}
$$

The table omits the `robot0_right_`
and `gripper0_right_` prefixes on the link names.

| Child | Translation in parent coordinates (m) | Fixed rotation $C_i$ | Hinge |
| --- | --- | --- | --- |
| `robot0_base` | $(-0.560,0,0.912)$ | $I_3$ | Fixed |
| `arm_base_link` | $(0,0,0)$ | $I_3$ | Fixed |
| `l0` | $(0,0,0.080)$ | $I_3$ | `j0` |
| `l1` | $(0.081,0.050,0.237)$ | $C_1$ | `j1` |
| `l2` | $(0,-0.140,0.1425)$ | $R_x(\pi/2)$ | `j2` |
| `l3` | $(0,-0.042,0.260)$ | $R_x(-\pi/2)$ | `j3` |
| `l4` | $(0,-0.125,-0.1265)$ | $R_x(\pi/2)$ | `j4` |
| `l5` | $(0,0.031,0.275)$ | $R_x(-\pi/2)$ | `j5` |
| `l6` | $(0,-0.110,0.1053)$ | $C_6$ | `j6` |
| `hand` | $(0,0,0.024)$ | $R_z(1.570800569)$ | Fixed |
| `gripper_base` | $(0,0,0)$ | $I_3$ | Fixed |
| `eef` | $(0,0,0.109)$ | $R_z(-\pi/2)$ | Fixed |
| `grip_site` | $(0,0,0)$ | $I_3$ | Fixed |

The remaining fixed rotations are

$$
R_x(\alpha)=
\begin{bmatrix}
1&0&0\\0&\cos\alpha&-\sin\alpha\\0&\sin\alpha&\cos\alpha
\end{bmatrix},
\qquad
C_1=\begin{bmatrix}0&-1&0\\0&0&1\\-1&0&0\end{bmatrix},
$$

$$
C_6\approx\begin{bmatrix}
-0.984808249&-0.173645363&0.000007326\\
-0.000007326&-0.000000641&-1.000000000\\
0.173645363&-0.984808249&-0.000000641
\end{bmatrix}.
$$

At the neutral reset, $q=(0,-1.18,0,2.18,0,0.57,-1.57)^T$ rad. A check
on the full chain is the resulting grip site pose

$$
T_{WG}^{\mathrm{neutral}}\approx
\begin{bmatrix}
-0.172857&0.984947&0.000789&-0.110317\\
0.984947&0.172857&-0.000001&0.160300\\
-0.000137&0.000777&-1.000000&1.019254\\
0&0&0&1
\end{bmatrix}.
$$

## Reproduce the examples

Run from the project root with the [simulation dependencies](README.md#run).
These commands print stage summaries. The full matrices above were
calculated from the poses at the indicated stages.

```bash
python autonomous_assembly.py --seed 42 --verbose
python autonomous_assembly.py --seed 42 --random-pole --verbose
```

The examples use Robosuite 1.5.2 and MuJoCo 3.3.7. To inspect the matrix
blocks directly, the following snippet can be evaluated inside
`Assembly.tool_target()` with NumPy imported as `np`.

```python
def matrix(pose):
    transform = np.eye(4)
    transform[:3, :3] = pose.rot
    transform[:3, 3] = pose.pos
    return transform


world_hole = matrix(self.scene.hole)
world_grip = matrix(self.scene.grip)
hole_grip = np.linalg.inv(world_hole) @ world_grip
tool_goal = matrix(hole_target) @ hole_grip
print(world_hole, world_grip, hole_grip, tool_goal, sep="\n\n")
```

The fixed-peg run completed in 349 steps and the randomized run in 432.
The final lateral errors were 0.087 mm and 0.051 mm respectively. For
the full state sequence and default settings, see
[How Sawyer assembles the square nut](ASSEMBLY_ALGORITHM.md).
