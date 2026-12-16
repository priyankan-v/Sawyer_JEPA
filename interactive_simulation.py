import time
import threading

import numpy as np
import mujoco
import mujoco.viewer

import robosuite as suite
import robosuite.macros as macros

from pynput import keyboard
from robosuite.controllers import load_composite_controller_config


# ============================================================
# 1. SIMULATION CONFIGURATION
# ============================================================

ENVIRONMENT = "NutAssemblySquare"
ROBOT = "Sawyer"
GRIPPER = "RethinkGripper"

CONTROL_FREQ = 20
HORIZON = 600

CAMERA_WIDTH = 256
CAMERA_HEIGHT = 256

POSITION_SENSITIVITY = 0.25
ROTATION_SENSITIVITY = 0.25

MIN_SENSITIVITY = 0.025
MAX_SENSITIVITY = 1.0

ENABLE_CAMERA_OBS = True

macros.IMAGE_CONVENTION = "opencv"


# ============================================================
# 2. CREATE ROBOSUITE ENVIRONMENT
# ============================================================

controller_config = load_composite_controller_config(
    controller="BASIC",
    robot=ROBOT,
)

env = suite.make(
    env_name=ENVIRONMENT,

    # Robot configuration
    robots=ROBOT,
    gripper_types=GRIPPER,
    controller_configs=controller_config,

    # Custom interactive viewer
    has_renderer=False,

    # Camera observations
    has_offscreen_renderer=ENABLE_CAMERA_OBS,
    use_camera_obs=ENABLE_CAMERA_OBS,

    camera_names=[
        "agentview",
        "robot0_eye_in_hand",
    ],

    camera_heights=CAMERA_HEIGHT,
    camera_widths=CAMERA_WIDTH,
    camera_depths=False,

    # Object observations
    use_object_obs=True,

    # Simulation configuration
    control_freq=CONTROL_FREQ,
    horizon=HORIZON,
    ignore_done=True,

    # Preserve model and data during resets
    hard_reset=False,

    # Reward configuration
    reward_shaping=True,
)

obs = env.reset()

# Native MuJoCo interfaces
model = env.sim.model._model
data = env.sim.data._data

action_low, action_high = env.action_spec

if env.action_dim != 7:
    env.close()

    raise RuntimeError(
        f"Expected 7 actions, but received {env.action_dim}. "
        "Check the controller configuration."
    )


# ============================================================
# 3. VISUAL QUALITY CONFIGURATION
# ============================================================

# Higher-resolution shadows
model.vis.quality.shadowsize = 4096

# Offscreen rendering multisampling
model.vis.quality.offsamples = 8

# Disable excessive fog
model.vis.map.fogstart = 10.0
model.vis.map.fogend = 50.0

# Improve headlight illumination
model.vis.headlight.active = 1

model.vis.headlight.ambient[:] = [
    0.35, 0.35, 0.35
]

model.vis.headlight.diffuse[:] = [
    0.65, 0.65, 0.65
]

model.vis.headlight.specular[:] = [
    0.25, 0.25, 0.25
]


# ============================================================
# 4. KEYBOARD STATE
# ============================================================

pressed_keys = set()
key_lock = threading.Lock()

gripper_command = -1.0

reset_requested = False
exit_requested = False
camera_reset_requested = False

paused = False
show_collision = False

position_sensitivity = POSITION_SENSITIVITY
rotation_sensitivity = ROTATION_SENSITIVITY


# ============================================================
# 5. KEYBOARD CALLBACKS
# ============================================================

def on_press(key):

    global gripper_command
    global reset_requested
    global exit_requested
    global camera_reset_requested
    global paused
    global show_collision

    global position_sensitivity
    global rotation_sensitivity

    if key == keyboard.Key.esc:

        with key_lock:
            exit_requested = True

        return

    try:
        char = key.char.lower()

    except (AttributeError, TypeError):
        return

    with key_lock:

        # Avoid repeated toggle events
        if char in pressed_keys:
            return

        pressed_keys.add(char)

        # ----------------------------------------------------
        # Gripper
        # ----------------------------------------------------

        if char == "g":

            gripper_command *= -1.0

            print(
                "Gripper:",
                "CLOSE" if gripper_command > 0 else "OPEN"
            )

        # ----------------------------------------------------
        # Simulation control
        # ----------------------------------------------------

        elif char == "r":

            reset_requested = True

        elif char == "p":

            paused = not paused

            print(
                "Simulation:",
                "PAUSED" if paused else "RUNNING"
            )

        elif char == "q":

            exit_requested = True

        # ----------------------------------------------------
        # Camera control
        # ----------------------------------------------------

        elif char == "v":

            camera_reset_requested = True

        # ----------------------------------------------------
        # Collision geometry
        # ----------------------------------------------------

        elif char == "b":

            show_collision = not show_collision

            print("Collision geometry:", show_collision)

        # ----------------------------------------------------
        # Increase sensitivity
        # ----------------------------------------------------

        elif char in ("+", "="):

            position_sensitivity = min(
                MAX_SENSITIVITY,
                position_sensitivity * 1.25
            )

            rotation_sensitivity = min(
                MAX_SENSITIVITY,
                rotation_sensitivity * 1.25
            )

            print(
                f"Sensitivity: {position_sensitivity:.3f}"
            )

        # ----------------------------------------------------
        # Decrease sensitivity
        # ----------------------------------------------------

        elif char == "-":

            position_sensitivity = max(
                MIN_SENSITIVITY,
                position_sensitivity / 1.25
            )

            rotation_sensitivity = max(
                MIN_SENSITIVITY,
                rotation_sensitivity / 1.25
            )

            print(
                f"Sensitivity: {position_sensitivity:.3f}"
            )


def on_release(key):

    try:
        char = key.char.lower()

    except (AttributeError, TypeError):
        return

    with key_lock:

        pressed_keys.discard(char)


# ============================================================
# 6. START KEYBOARD LISTENER
# ============================================================

listener = keyboard.Listener(
    on_press=on_press,
    on_release=on_release,
)

listener.start()


# ============================================================
# 7. GENERATE CONTROL ACTION
# ============================================================

def get_action():

    action = np.zeros(
        env.action_dim,
        dtype=np.float64
    )

    with key_lock:

        keys = pressed_keys.copy()

        pos_scale = position_sensitivity
        rot_scale = rotation_sensitivity

        grip = gripper_command

    # --------------------------------------------------------
    # Cartesian translation
    # --------------------------------------------------------

    action[0] = (
        int("w" in keys) - int("s" in keys)
    ) * pos_scale

    action[1] = (
        int("a" in keys) - int("d" in keys)
    ) * pos_scale

    action[2] = (
        int("e" in keys) - int("c" in keys)
    ) * pos_scale

    # --------------------------------------------------------
    # Cartesian rotation
    # --------------------------------------------------------

    action[3] = (
        int("u" in keys) - int("j" in keys)
    ) * rot_scale

    action[4] = (
        int("i" in keys) - int("k" in keys)
    ) * rot_scale

    action[5] = (
        int("o" in keys) - int("l" in keys)
    ) * rot_scale

    # --------------------------------------------------------
    # Gripper
    # --------------------------------------------------------

    action[6] = grip

    return np.clip(
        action,
        action_low,
        action_high,
    )


# ============================================================
# 8. CONFIGURE INTERACTIVE CAMERA
# ============================================================

def configure_camera(viewer):

    viewer.cam.type = (
        mujoco.mjtCamera.mjCAMERA_FREE
    )

    # Workspace center
    viewer.cam.lookat[:] = [
        0.0,
        0.0,
        0.95,
    ]

    # Camera distance
    viewer.cam.distance = 1.8

    # Horizontal viewing angle
    viewer.cam.azimuth = 135

    # Vertical viewing angle
    viewer.cam.elevation = -30


# ============================================================
# 9. CONFIGURE VIEWER APPEARANCE
# ============================================================

def configure_visualization(viewer):

    # --------------------------------------------------------
    # Geometry visibility
    # --------------------------------------------------------

    # Robosuite collision meshes
    viewer.opt.geomgroup[0] = 0

    # Robosuite visual meshes
    viewer.opt.geomgroup[1] = 1

    # Hide reference markers and sites
    viewer.opt.sitegroup[:] = 0

    # --------------------------------------------------------
    # Disable debugging visualizations
    # --------------------------------------------------------

    viewer.opt.flags[
        mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
    ] = False

    viewer.opt.flags[
        mujoco.mjtVisFlag.mjVIS_CONTACTFORCE
    ] = False

    viewer.opt.flags[
        mujoco.mjtVisFlag.mjVIS_JOINT
    ] = False

    viewer.opt.flags[
        mujoco.mjtVisFlag.mjVIS_ACTUATOR
    ] = False

    viewer.opt.flags[
        mujoco.mjtVisFlag.mjVIS_INERTIA
    ] = False

    # Enable textures
    viewer.opt.flags[
        mujoco.mjtVisFlag.mjVIS_TEXTURE
    ] = True

    # Hide coordinate frames
    viewer.opt.frame = (
        mujoco.mjtFrame.mjFRAME_NONE
    )

    # Hide object labels
    viewer.opt.label = (
        mujoco.mjtLabel.mjLABEL_NONE
    )


# ============================================================
# 10. PRINT SIMULATION INFORMATION
# ============================================================

print("\n" + "=" * 65)

print("             SAWYER MANIPULATION SIMULATOR")

print("=" * 65)

print(f"Environment       : {ENVIRONMENT}")
print(f"Robot             : {ROBOT}")
print(f"Gripper           : {GRIPPER}")
print(f"Action dimensions : {env.action_dim}")
print(f"Control frequency : {CONTROL_FREQ} Hz")
print(f"Physics timestep  : {model.opt.timestep} s")
print(f"Number of bodies  : {model.nbody}")
print(f"Number of joints  : {model.njnt}")
print(f"Number of cameras : {model.ncam}")
print(f"Number of sensors : {model.nsensor}")

print("=" * 65)

print("""
CARTESIAN TRANSLATION
-------------------------------------------------------------
W / S       : Move along positive / negative X
A / D       : Move along positive / negative Y
E / C       : Move along positive / negative Z

CARTESIAN ROTATION
-------------------------------------------------------------
U / J       : Rotate about X
I / K       : Rotate about Y
O / L       : Rotate about Z

GRIPPER
-------------------------------------------------------------
G           : Open / close gripper

SIMULATION
-------------------------------------------------------------
P           : Pause / resume
R           : Reset environment
Q / ESC     : Exit

CONTROL SENSITIVITY
-------------------------------------------------------------
+           : Increase sensitivity
-           : Decrease sensitivity

VISUALIZATION
-------------------------------------------------------------
V           : Reset camera position
B           : Toggle collision geometry

MOUSE
-------------------------------------------------------------
Left drag   : Rotate camera
Right drag  : Pan camera
Scroll      : Zoom in / out

=============================================================
""")


# ============================================================
# 11. INTERACTIVE SIMULATION LOOP
# ============================================================

step = 0

try:

    with mujoco.viewer.launch_passive(
        model,
        data,

        # Clean viewport
        show_left_ui=False,
        show_right_ui=False,

    ) as viewer:

        # Initial camera and rendering configuration
        with viewer.lock():

            configure_camera(viewer)
            configure_visualization(viewer)

        viewer.sync()

        # ----------------------------------------------------
        # Main simulation loop
        # ----------------------------------------------------

        while viewer.is_running():

            start_time = time.perf_counter()

            # Read shared keyboard state
            with key_lock:

                should_exit = exit_requested
                should_reset = reset_requested
                should_reset_camera = camera_reset_requested

                is_paused = paused
                collision_visible = show_collision

                reset_requested = False
                camera_reset_requested = False

            # ------------------------------------------------
            # Exit simulation
            # ------------------------------------------------

            if should_exit:
                break

            # ------------------------------------------------
            # Reset camera
            # ------------------------------------------------

            if should_reset_camera:

                with viewer.lock():
                    configure_camera(viewer)

            # ------------------------------------------------
            # Reset environment
            # ------------------------------------------------

            if should_reset:

                obs = env.reset()

                # Verify that the native objects remain valid
                if (
                    env.sim.model._model is not model
                    or env.sim.data._data is not data
                ):
                    raise RuntimeError(
                        "Environment reset replaced the model "
                        "or data objects."
                    )

                with key_lock:

                    gripper_command = -1.0
                    pressed_keys.clear()

                step = 0

                print("\nEnvironment reset.")

            # ------------------------------------------------
            # Update geometry visibility
            # ------------------------------------------------

            with viewer.lock():

                viewer.opt.geomgroup[0] = int(
                    collision_visible
                )

                viewer.opt.geomgroup[1] = 1

            # ------------------------------------------------
            # Advance simulation
            # ------------------------------------------------

            if not is_paused:

                action = get_action()

                obs, reward, done, info = env.step(
                    action
                )

                step += 1

                # --------------------------------------------
                # Camera observations
                # --------------------------------------------

                if ENABLE_CAMERA_OBS:

                    external_image = obs[
                        "agentview_image"
                    ]

                    wrist_image = obs[
                        "robot0_eye_in_hand_image"
                    ]

                # --------------------------------------------
                # Simulation information
                # --------------------------------------------

                if step % CONTROL_FREQ == 0:

                    print(
                        f"Step: {step:05d} | "
                        f"Time: {data.time:7.2f} s | "
                        f"Reward: {reward:.4f} | "
                        f"Sensitivity: "
                        f"{position_sensitivity:.3f}"
                    )

            # ------------------------------------------------
            # Synchronize interactive viewer
            # ------------------------------------------------

            viewer.sync()

            # ------------------------------------------------
            # Maintain control frequency
            # ------------------------------------------------

            elapsed = (
                time.perf_counter() - start_time
            )

            sleep_time = (
                1.0 / CONTROL_FREQ - elapsed
            )

            if sleep_time > 0:

                time.sleep(sleep_time)


# ============================================================
# 12. CLEANUP
# ============================================================

except KeyboardInterrupt:

    print("\nSimulation interrupted.")


finally:

    listener.stop()

    env.close()

    print("\nSimulation closed.")