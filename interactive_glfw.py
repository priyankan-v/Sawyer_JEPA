import time

import glfw
import mujoco
import numpy as np
import cv2

import robosuite as suite
import robosuite.macros as macros

from robosuite.controllers import load_composite_controller_config
from robosuite.controllers.parts.generic.joint_pos import JointPositionController


# ============================================================
# 1. CONFIGURATION
# ============================================================

ENVIRONMENT = "NutAssemblySquare"
# ENVIRONMENT = "Lift"
ROBOT = "Sawyer"
GRIPPER = "RethinkGripper"

WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 1000

CONTROL_FREQ = 20
CONTROL_DT = 1.0 / CONTROL_FREQ

POSITION_SENSITIVITY = 1.0
ROTATION_SENSITIVITY = 0.75

# Maximum joint-position offset per normalized wrist command (rad).
WRIST_JOINT_STEP = 0.12
CARTESIAN_STEP = 0.03  # m per full-scale OSC command
COMMAND_RAMP = 0.35   # normalized units per control step, only on acceleration

# Smooth neutral-return trajectory limits (simulation only).
HOME_MAX_SPEED = 1.25       # rad/s, reference trajectory
HOME_MAX_ACCEL = 3.0        # rad/s^2, reference trajectory
HOME_MIN_DURATION = 2.0     # s
HOME_POSITION_TOL = 0.02    # rad
HOME_VELOCITY_TOL = 0.05    # rad/s
HOME_SETTLE_TIMEOUT = 3.0   # s after reference reaches neutral
EE_MARKER_RADIUS = 0.008

MIN_SENSITIVITY = 0.025
MAX_SENSITIVITY = 1.0

ENABLE_CAMERA_OBS = True
CAMERA_WIDTH = 256
CAMERA_HEIGHT = 256

macros.IMAGE_CONVENTION = "opencv"


# ============================================================
# 2. SIMULATION CLASS
# ============================================================

class SawyerSimulator:

    def __init__(self):

        self.env = None
        self.window = None
        self.context = None

        self.position_sensitivity = POSITION_SENSITIVITY
        self.rotation_sensitivity = ROTATION_SENSITIVITY

        self.gripper_command = -1.0

        self.paused = False
        self.reset_requested = False
        self.show_collision = False
        self.show_overlay = True

        self.step = 0
        self.reward = 0.0
        self.success = False

        self.last_mouse_x = 0
        self.last_mouse_y = 0

        self.left_pressed = False
        self.right_pressed = False
        self.middle_pressed = False

        self.external_image = None
        self.wrist_image = None

        # Wrist jogging state is independent of the existing OSC controller.
        self.wrist_controller = None
        self.wrist_target = None
        self.previous_wrist_command = np.zeros(3)
        self.previous_manual_command = np.zeros(6)
        self.home_requested = False
        self.home_plan = None

        try:

            self.create_environment()
            self.configure_visual_quality()
            self.create_window()
            self.create_viewer()
            self.register_callbacks()

        except Exception:

            self.close()
            raise


    # ========================================================
    # 3. ROBOSUITE ENVIRONMENT
    # ========================================================

    def create_environment(self):

        controller_config = load_composite_controller_config(
            controller="BASIC",
            robot=ROBOT,
        )

        arm_config = controller_config["body_parts"]["right"]

        arm_config.update({
            "type": "OSC_POSE",

            "output_max": [
                CARTESIAN_STEP, CARTESIAN_STEP, CARTESIAN_STEP,
                0.10, 0.10, 0.10
            ],

            "output_min": [
                -CARTESIAN_STEP, -CARTESIAN_STEP, -CARTESIAN_STEP,
                -0.10, -0.10, -0.10
            ],

            "kp": 100,
            "damping_ratio": 1.2,

            "impedance_mode": "fixed",
            "input_type": "delta",
            "input_ref_frame": "base",
        })

        self.env = suite.make(

            env_name=ENVIRONMENT,

            robots=ROBOT,
            gripper_types=GRIPPER,
            controller_configs=controller_config,

            # Custom GLFW renderer
            has_renderer=False,

            # Camera observations
            has_offscreen_renderer=ENABLE_CAMERA_OBS,
            # Capture the four RGB images explicitly once per step below;
            # avoid having Robosuite render them a second time automatically.
            use_camera_obs=False,

            camera_names=[
                "agentview",
                "robot0_eye_in_hand",
                "robot0_robotview",
                "sideview",
            ],

            camera_heights=CAMERA_HEIGHT,
            camera_widths=CAMERA_WIDTH,
            camera_depths=False,

            use_object_obs=True,
            initialization_noise=None,

            control_freq=CONTROL_FREQ,
            horizon=600,
            ignore_done=True,

            hard_reset=False,
            reward_shaping=True,
        )

        self.obs = self.env.reset()
        self.update_camera_observations()

        print("\n========== AVAILABLE CAMERAS ==========")

        for camera_id, camera_name in enumerate(
            self.env.sim.model.camera_names
        ):
            print(
                f"ID: {camera_id} | "
                f"Name: {camera_name} | "
                f"Position: {self.env.sim.data.cam_xpos[camera_id]}"
            )

        print("=======================================")

        if ENABLE_CAMERA_OBS:
            print(
                "Both images identical:",
                np.array_equal(
                    self.obs["agentview_image"],
                    self.obs["robot0_eye_in_hand_image"]
                )
            )

        # Verify camera observations
        print("\n========== CAMERA OBSERVATIONS ==========")

        for key, value in self.obs.items():
            if key.endswith("_image"):
                print(
                    f"{key}: "
                    f"shape={value.shape}, "
                    f"dtype={value.dtype}"
                )

        print("=========================================")

        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data

        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE,
            "gripper0_right_grip_site",
        )
        if self.ee_site_id < 0:
            raise RuntimeError("End-effector grip site not found")

        # Resolve all seven Sawyer arm joints by name, not by global qpos order.
        prefix = self.env.robots[0].robot_model.naming_prefix
        joint_names = [f"{prefix}right_j{i}" for i in range(7)]
        self.arm_joint_ids = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in joint_names
        ], dtype=int)
        if np.any(self.arm_joint_ids < 0):
            raise RuntimeError(f"Could not resolve Sawyer joints: {joint_names}")
        self.arm_qpos_ids = self.model.jnt_qposadr[self.arm_joint_ids].copy()
        self.arm_dof_ids = self.model.jnt_dofadr[self.arm_joint_ids].copy()

        # With initialization noise disabled, the startup configuration is
        # the task's default Sawyer neutral pose (not all-zero joint angles).
        self.neutral_qpos = self.data.qpos[self.arm_qpos_ids].copy()
        self.wrist_target = self.neutral_qpos.copy()
        print("Neutral joint pose [rad]:", np.round(self.neutral_qpos, 4))

        self.action_low, self.action_high = (
            self.env.action_spec
        )

        if self.env.action_dim != 7:

            raise RuntimeError(
                f"Expected 7 action dimensions, "
                f"received {self.env.action_dim}"
            )

        print("\nEnvironment initialized successfully")
        print("Robot:", ROBOT)
        print("Environment:", ENVIRONMENT)
        print("Action dimension:", self.env.action_dim)
        print("Physics timestep:", self.model.opt.timestep)
        print("Control frequency:", CONTROL_FREQ)


    # ========================================================
    # 4. VISUAL QUALITY
    # ========================================================

    def configure_visual_quality(self):

        self.model.vis.quality.shadowsize = 4096
        self.model.vis.quality.offsamples = 4

        self.model.vis.map.fogstart = 10.0
        self.model.vis.map.fogend = 50.0

        self.model.vis.headlight.active = 1

        self.model.vis.headlight.ambient[:] = [
            0.35, 0.35, 0.35
        ]

        self.model.vis.headlight.diffuse[:] = [
            0.65, 0.65, 0.65
        ]

        self.model.vis.headlight.specular[:] = [
            0.25, 0.25, 0.25
        ]


    # ========================================================
    # 5. GLFW WINDOW
    # ========================================================

    def create_window(self):

        if not glfw.init():

            raise RuntimeError(
                "Failed to initialize GLFW"
            )

        glfw.window_hint(glfw.SAMPLES, 4)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)

        glfw.window_hint(
            glfw.CONTEXT_CREATION_API,
            glfw.EGL_CONTEXT_API
        )

        self.window = glfw.create_window(
            WINDOW_WIDTH,
            WINDOW_HEIGHT,
            "Sawyer | Fine Manipulation Simulator",
            None,
            None,
        )

        if not self.window:

            raise RuntimeError(
                "Failed to create GLFW window"
            )

        glfw.make_context_current(self.window)

        # Enable vertical synchronization
        glfw.swap_interval(1)


    # ========================================================
    # 6. MUJOCO RENDERING INTERFACE
    # ========================================================

    def create_viewer(self):

        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()

        mujoco.mjv_defaultCamera(self.camera)
        mujoco.mjv_defaultOption(self.options)

        self.scene = mujoco.MjvScene(
            self.model,
            maxgeom=10000,
        )

        self.context = mujoco.MjrContext(
            self.model,
            mujoco.mjtFontScale.mjFONTSCALE_150,
        )

        mujoco.mjr_setBuffer(
            mujoco.mjtFramebuffer.mjFB_WINDOW,
            self.context,
        )

        self.reset_camera()

        # Hide collision meshes
        self.options.geomgroup[0] = 0

        # Display detailed visual meshes
        self.options.geomgroup[1] = 1

        # Hide reference sites
        self.options.sitegroup[:] = 0

        # Disable debugging visualizations
        self.options.flags[
            mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
        ] = False

        self.options.flags[
            mujoco.mjtVisFlag.mjVIS_CONTACTFORCE
        ] = False

        self.options.flags[
            mujoco.mjtVisFlag.mjVIS_JOINT
        ] = False

        self.options.flags[
            mujoco.mjtVisFlag.mjVIS_INERTIA
        ] = False

        # Rendering options
        self.scene.flags[
            mujoco.mjtRndFlag.mjRND_SHADOW
        ] = True

        self.scene.flags[
            mujoco.mjtRndFlag.mjRND_REFLECTION
        ] = True

        self.scene.flags[
            mujoco.mjtRndFlag.mjRND_WIREFRAME
        ] = False


    # ========================================================
    # 7. CAMERA CONFIGURATION
    # ========================================================

    def reset_camera(self):

        self.camera.type = (
            mujoco.mjtCamera.mjCAMERA_FREE
        )

        self.camera.lookat[:] = [
            0.0,
            0.0,
            0.95,
        ]

        self.camera.distance = 1.8
        self.camera.azimuth = 135
        self.camera.elevation = -30


    # ========================================================
    # 8. GLFW CALLBACKS
    # ========================================================

    def register_callbacks(self):

        glfw.set_key_callback(
            self.window,
            self.keyboard_callback,
        )

        glfw.set_mouse_button_callback(
            self.window,
            self.mouse_button_callback,
        )

        glfw.set_cursor_pos_callback(
            self.window,
            self.mouse_move_callback,
        )

        glfw.set_scroll_callback(
            self.window,
            self.scroll_callback,
        )


    # ========================================================
    # 9. KEYBOARD CALLBACK
    # ========================================================

    def keyboard_callback(
        self,
        window,
        key,
        scancode,
        action,
        mods,
    ):

        # Toggle commands execute only once per key press
        if action != glfw.PRESS:
            return

        # Exit
        if key in (
            glfw.KEY_ESCAPE,
            glfw.KEY_Q,
        ):

            glfw.set_window_should_close(
                self.window,
                True,
            )

        # Gripper
        elif key == glfw.KEY_G:

            self.gripper_command *= -1.0

            print(
                "Gripper:",
                "CLOSE"
                if self.gripper_command > 0
                else "OPEN"
            )

        # Pause
        elif key == glfw.KEY_P:

            self.paused = not self.paused

        # Reset
        elif key == glfw.KEY_R:

            self.reset_requested = True

        # Plan a smooth arm-only return to the neutral pose.
        elif key == glfw.KEY_N:

            self.home_requested = True

        # Reset camera
        elif key == glfw.KEY_V:

            self.reset_camera()

        # Toggle collision geometry
        elif key == glfw.KEY_B:

            self.show_collision = (
                not self.show_collision
            )

            self.options.geomgroup[0] = int(
                self.show_collision
            )

        # Toggle text overlay
        elif key == glfw.KEY_H:

            self.show_overlay = (
                not self.show_overlay
            )

        # Increase sensitivity
        elif key in (
            glfw.KEY_EQUAL,
            glfw.KEY_KP_ADD,
        ):

            self.position_sensitivity = min(
                MAX_SENSITIVITY,
                self.position_sensitivity * 1.25,
            )

            self.rotation_sensitivity = min(
                MAX_SENSITIVITY,
                self.rotation_sensitivity * 1.25,
            )

        # Decrease sensitivity
        elif key in (
            glfw.KEY_MINUS,
            glfw.KEY_KP_SUBTRACT,
        ):

            self.position_sensitivity = max(
                MIN_SENSITIVITY,
                self.position_sensitivity / 1.25,
            )

            self.rotation_sensitivity = max(
                MIN_SENSITIVITY,
                self.rotation_sensitivity / 1.25,
            )


    # ========================================================
    # 10. MOUSE BUTTON CALLBACK
    # ========================================================

    def mouse_button_callback(
        self,
        window,
        button,
        action,
        mods,
    ):

        self.left_pressed = (
            glfw.get_mouse_button(
                window,
                glfw.MOUSE_BUTTON_LEFT,
            ) == glfw.PRESS
        )

        self.right_pressed = (
            glfw.get_mouse_button(
                window,
                glfw.MOUSE_BUTTON_RIGHT,
            ) == glfw.PRESS
        )

        self.middle_pressed = (
            glfw.get_mouse_button(
                window,
                glfw.MOUSE_BUTTON_MIDDLE,
            ) == glfw.PRESS
        )

        (
            self.last_mouse_x,
            self.last_mouse_y,
        ) = glfw.get_cursor_pos(window)


    # ========================================================
    # 11. MOUSE MOVEMENT
    # ========================================================

    def mouse_move_callback(
        self,
        window,
        xpos,
        ypos,
    ):

        dx = xpos - self.last_mouse_x
        dy = ypos - self.last_mouse_y

        self.last_mouse_x = xpos
        self.last_mouse_y = ypos

        if not (
            self.left_pressed
            or self.right_pressed
            or self.middle_pressed
        ):

            return

        width, height = glfw.get_window_size(
            window
        )

        if height <= 0:
            return

        shift_pressed = (

            glfw.get_key(
                window,
                glfw.KEY_LEFT_SHIFT,
            ) == glfw.PRESS

            or

            glfw.get_key(
                window,
                glfw.KEY_RIGHT_SHIFT,
            ) == glfw.PRESS
        )

        # Right mouse button: translation
        if self.right_pressed:

            mouse_action = (
                mujoco.mjtMouse.mjMOUSE_MOVE_H
                if shift_pressed
                else mujoco.mjtMouse.mjMOUSE_MOVE_V
            )

        # Left mouse button: rotation
        elif self.left_pressed:

            mouse_action = (
                mujoco.mjtMouse.mjMOUSE_ROTATE_H
                if shift_pressed
                else mujoco.mjtMouse.mjMOUSE_ROTATE_V
            )

        # Middle mouse button: zoom
        else:

            mouse_action = (
                mujoco.mjtMouse.mjMOUSE_ZOOM
            )

        mujoco.mjv_moveCamera(
            self.model,
            mouse_action,
            dx / height,
            dy / height,
            self.scene,
            self.camera,
        )


    # ========================================================
    # 12. MOUSE SCROLL
    # ========================================================

    def scroll_callback(
        self,
        window,
        xoffset,
        yoffset,
    ):

        mujoco.mjv_moveCamera(
            self.model,
            mujoco.mjtMouse.mjMOUSE_ZOOM,
            0.0,
            -0.05 * yoffset,
            self.scene,
            self.camera,
        )


    # ========================================================
    # 13. CONTINUOUS KEYBOARD INPUT
    # ========================================================

    def key_pressed(self, key):

        return (
            glfw.get_key(
                self.window,
                key,
            ) == glfw.PRESS
        )


    # ========================================================
    # 14. GENERATE ROBOT ACTION
    # ========================================================

    def get_action(self):

        action = np.zeros(
            self.env.action_dim,
            dtype=np.float64,
        )

        # No movement if window is unfocused
        focused = glfw.get_window_attrib(
            self.window,
            glfw.FOCUSED,
        )

        if focused:

            # Cartesian translation
            action[0] = (

                self.key_pressed(glfw.KEY_W)
                - self.key_pressed(glfw.KEY_S)

            ) * self.position_sensitivity

            action[1] = (

                self.key_pressed(glfw.KEY_A)
                - self.key_pressed(glfw.KEY_D)

            ) * self.position_sensitivity

            action[2] = (

                self.key_pressed(glfw.KEY_E)
                - self.key_pressed(glfw.KEY_C)

            ) * self.position_sensitivity

            # Individual wrist-joint rotation (J4, J5, J6)
            action[3] = (

                self.key_pressed(glfw.KEY_U)
                - self.key_pressed(glfw.KEY_J)

            ) * self.rotation_sensitivity

            action[4] = (

                self.key_pressed(glfw.KEY_I)
                - self.key_pressed(glfw.KEY_K)

            ) * self.rotation_sensitivity

            action[5] = (

                self.key_pressed(glfw.KEY_O)
                - self.key_pressed(glfw.KEY_L)

            ) * self.rotation_sensitivity

        # Ramp up new movement commands to avoid an abrupt full-size step.
        # A release immediately commands zero; reversal starts a fresh ramp.
        for i in range(6):
            requested = action[i]
            previous = self.previous_manual_command[i]
            if abs(requested) < 1e-9:
                action[i] = 0.0
            else:
                if requested * previous < 0:
                    previous = 0.0
                if abs(requested) > abs(previous):
                    action[i] = np.sign(requested) * min(
                        abs(requested), abs(previous) + COMMAND_RAMP
                    )
            self.previous_manual_command[i] = action[i]

        # Gripper command
        action[6] = self.gripper_command

        return np.clip(
            action,
            self.action_low,
            self.action_high,
        )


    # ========================================================
    # 15. CAMERA OBSERVATIONS
    # ========================================================

    def update_camera_observations(self):

        if not ENABLE_CAMERA_OBS:
            return

        # External camera
        self.external_image = self.env.sim.render(
            camera_name="agentview",
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        ).copy()
        self.obs["agentview_image"] = np.flipud(self.external_image).copy()

        # Wrist camera
        self.wrist_image = self.env.sim.render(
            camera_name="robot0_eye_in_hand",
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        ).copy()
        self.obs["robot0_eye_in_hand_image"] = np.flipud(self.wrist_image).copy()

        # Robot-side camera
        self.head_image = self.env.sim.render(
            camera_name="robot0_robotview",
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        ).copy()
        self.obs["robot0_robotview_image"] = np.flipud(self.head_image).copy()

        # Table-side camera
        self.table_image = self.env.sim.render(
            camera_name="sideview",
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        ).copy()
        self.obs["sideview_image"] = np.flipud(self.table_image).copy()

        # Convert images for OpenCV display
        camera_views = [
            ("External Camera", self.external_image),
            ("Wrist Camera", self.wrist_image),
            ("Robot View Camera", self.head_image),
            ("Table Side Camera", self.table_image),
        ]

        for title, image in camera_views:

            view = cv2.cvtColor(
                np.flipud(image),
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow(title, view)

        cv2.waitKey(1)


    # ========================================================
    # 16. RESET SIMULATION
    # ========================================================

    def reset_environment(self):

        self.obs = self.env.reset()

        # Verify model and data remain valid
        if (
            self.env.sim.model._model is not self.model
            or self.env.sim.data._data is not self.data
        ):

            raise RuntimeError(
                "Environment reset replaced the model "
                "or data objects."
            )

        self.step = 0
        self.reward = 0.0
        self.success = False

        self.gripper_command = -1.0

        self.reset_requested = False

        # Reset all control state and hold the same neutral joint pose.
        self.home_requested = False
        self.home_plan = None
        self.wrist_controller = None
        self.previous_wrist_command[:] = 0.0
        self.previous_manual_command[:] = 0.0

        # Normally Robosuite already restores neutral because noise is off.
        # Guarantee the same pose if a task-specific reset overrides it.
        if not np.allclose(
            self.data.qpos[self.arm_qpos_ids], self.neutral_qpos, atol=1e-8, rtol=0
        ):
            self.data.qpos[self.arm_qpos_ids] = self.neutral_qpos
            self.data.qvel[self.arm_dof_ids] = 0.0
            mujoco.mj_forward(self.model, self.data)
            controller = self.env.robots[0].composite_controller.part_controllers["right"]
            controller.update(force=True)
            controller.initial_joint = self.neutral_qpos.copy()
            controller.reset_goal()
            self.obs = self.env._get_observations(force_update=True)

        self.wrist_target = self.neutral_qpos.copy()

        self.update_camera_observations()

        print("Environment reset")


    # ========================================================
    # 17. PHYSICS AND ROBOT CONTROL
    # ========================================================

    def get_wrist_controller(self, osc_controller):
        """Create Robosuite's existing joint-position controller on demand."""

        if self.wrist_controller is None:
            self.wrist_controller = JointPositionController(
                sim=self.env.sim,
                joint_indexes={
                    "joints": self.arm_joint_ids.tolist(),
                    "qpos": self.arm_qpos_ids.tolist(),
                    "qvel": self.arm_dof_ids.tolist(),
                },
                actuator_range=osc_controller.actuator_limits,
                ref_name="gripper0_right_grip_site",
                kp=100,
                damping_ratio=1.2,
                impedance_mode="fixed",
                policy_freq=CONTROL_FREQ,
                input_type="delta",
            )

        return self.wrist_controller


    def plan_neutral_return(self):
        """Create a time-scaled minimum-jerk reference in seven-joint space."""
        q0 = self.data.qpos[self.arm_qpos_ids].copy()
        qf = self.neutral_qpos.copy()
        distance = float(np.max(np.abs(qf - q0)))

        # A quintic has max normalized velocity 1.875 and
        # max normalized acceleration 10/sqrt(3).
        duration = max(
            HOME_MIN_DURATION,
            1.875 * distance / HOME_MAX_SPEED,
            np.sqrt((10.0 / np.sqrt(3.0)) * distance / HOME_MAX_ACCEL),
        )

        self.home_plan = {
            "start": q0,
            "target": qf,
            "time": float(self.data.time),
            "duration": float(duration),
        }
        self.wrist_target = q0.copy()
        self.previous_wrist_command[:] = 0.0
        self.home_requested = False
        print(f"Returning to neutral (planned {duration:.2f} s)...")

    def home_reference(self):
        plan = self.home_plan
        elapsed = max(0.0, self.data.time - plan["time"])
        u = np.clip((elapsed + CONTROL_DT) / plan["duration"], 0.0, 1.0)
        blend = 10 * u**3 - 15 * u**4 + 6 * u**5
        return plan["start"] + blend * (plan["target"] - plan["start"])

    def apply_joint_target(self, controller, action):
        """Track a joint-space target using the existing Robosuite controller."""
        joint_controller = self.get_wrist_controller(controller)
        limited = self.model.jnt_limited[self.arm_joint_ids].astype(bool)
        limits = self.model.jnt_range[self.arm_joint_ids]
        self.wrist_target[limited] = np.clip(
            self.wrist_target[limited], limits[limited, 0], limits[limited, 1]
        )

        joint_controller.update(force=True)
        joint_controller.set_goal(np.zeros(7), set_qpos=self.wrist_target.copy())

        # Preserve the original environment and gripper-controller interface.
        env_action = action.copy()
        env_action[:6] = 0.0
        original_run_controller = controller.run_controller
        controller.run_controller = joint_controller.run_controller
        try:
            return self.env.step(env_action)
        finally:
            controller.run_controller = original_run_controller
            controller.new_update = True

    def simulation_step(self):

        action = self.get_action()

        controller = (
            self.env.robots[0]
            .composite_controller
            .part_controllers["right"]
        )

        # Retain the original null-space correction and achieved-mode OSC.
        controller.initial_joint = self.data.qpos[self.arm_qpos_ids].copy()
        controller.set_goal_update_mode("achieved")

        translation_active = np.any(np.abs(action[:3]) > 1e-6)
        wrist_command = action[3:6].copy()
        rotation_active = np.any(np.abs(wrist_command) > 1e-6)

        # N starts a new trajectory from the measured arm configuration.
        # A manual motion key cancels an in-progress return.
        if self.home_requested:
            self.plan_neutral_return()
            translation_active = False
            rotation_active = False
            wrist_command[:] = 0.0
        elif self.home_plan is not None and (translation_active or rotation_active):
            self.home_plan = None
            self.wrist_target = self.data.qpos[self.arm_qpos_ids].copy()
            self.previous_wrist_command[:] = 0.0
            print("Neutral return cancelled by manual movement.")

        if self.home_plan is not None:
            self.wrist_target = self.home_reference()
            self.obs, self.reward, done, info = self.apply_joint_target(
                controller, action
            )

            elapsed = self.data.time - self.home_plan["time"]
            if elapsed >= self.home_plan["duration"]:
                q = self.data.qpos[self.arm_qpos_ids].copy()
                dq = self.data.qvel[self.arm_dof_ids]
                error = np.max(np.abs(q - self.neutral_qpos))
                if error <= HOME_POSITION_TOL and np.max(np.abs(dq)) <= HOME_VELOCITY_TOL:
                    self.home_plan = None
                    self.wrist_target = self.neutral_qpos.copy()
                    print("Neutral pose reached.")
                elif elapsed >= self.home_plan["duration"] + HOME_SETTLE_TIMEOUT:
                    self.home_plan = None
                    self.wrist_target = q
                    print(f"Neutral return stopped: error {error:.3f} rad.")

        # The last wrist target is held until translation resumes.
        elif not translation_active and (
            rotation_active or self.wrist_target is not None
        ):
            q = self.data.qpos[self.arm_qpos_ids].copy()

            if self.wrist_target is None:
                self.wrist_target = q.copy()

            # Keep J0-J3 at their entry positions; jog J4-J6 independently.
            for i, command in enumerate(wrist_command):
                j = i + 4
                if abs(command) > 1e-6:
                    self.wrist_target[j] = q[j] + WRIST_JOINT_STEP * command
                elif abs(self.previous_wrist_command[i]) > 1e-6:
                    self.wrist_target[j] = q[j]

            self.previous_wrist_command = wrist_command.copy()
            self.obs, self.reward, done, info = self.apply_joint_target(
                controller, action
            )
        else:
            # Resume the original Cartesian translation controller from the
            # current pose, not an old target from before wrist jogging.
            if self.wrist_target is not None:
                self.wrist_target = None
                self.previous_wrist_command[:] = 0.0
                controller.update(force=True)
                controller.reset_goal()

            action[3:6] = 0.0
            self.obs, self.reward, done, info = self.env.step(action)

        self.step += 1

        self.success = bool(
            self.env._check_success()
        )

        self.update_camera_observations()

        # ---------------------------------------------------------
        # Future dataset recorder
        # ---------------------------------------------------------
        #
        # record(
        #     observation=self.obs,
        #     action=action,
        #     simulation_time=self.data.time,
        #     reward=self.reward,
        # )


    # ========================================================
    # 18. TEXT OVERLAYS
    # ========================================================

    def draw_overlay(self, viewport):

        if not self.show_overlay:
            return

        title = (
            "SAWYER MANIPULATION SIMULATOR\n"
            "Environment\n"
            "Simulation\n"
            "Arm mode\n"
            "Time\n"
            "Steps\n"
            "Reward\n"
            "Assembly success\n"
            "Sensitivity\n"
            "Gripper"
        )

        values = (
            "\n"
            f"{ENVIRONMENT}\n"
            f"{'PAUSED' if self.paused else 'RUNNING'}\n"
            f"{'NEUTRAL RETURN' if self.home_plan is not None else ('JOINT HOLD/JOG' if self.wrist_target is not None else 'CARTESIAN')}\n"
            f"{self.data.time:.2f} s\n"
            f"{self.step}\n"
            f"{self.reward:.4f}\n"
            f"{'YES' if self.success else 'NO'}\n"
            f"{self.position_sensitivity:.3f}\n"
            f"{'CLOSE' if self.gripper_command > 0 else 'OPEN'}"
        )

        mujoco.mjr_overlay(

            mujoco.mjtFont.mjFONT_NORMAL,

            mujoco.mjtGridPos.mjGRID_TOPLEFT,

            viewport,

            title,

            values,

            self.context,
        )

        controls = (
            "W/S : X translation\n"
            "A/D : Y translation\n"
            "E/C : Z translation\n"
            "U/J : J4 rotation\n"
            "I/K : J5 rotation\n"
            "O/L : J6 rotation\n"
            "G   : Gripper\n"
            "P   : Pause / Resume\n"
            "R   : Reset environment\n"
            "N   : Return to neutral\n"
            "V   : Reset camera\n"
            "+/- : Sensitivity\n"
            "H   : Hide information\n"
            "ESC : Exit"
        )

        mujoco.mjr_overlay(

            mujoco.mjtFont.mjFONT_NORMAL,

            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,

            viewport,

            controls,

            "",

            self.context,
        )


    # ========================================================
    # 19. RENDER INTERACTIVE 3D SCENE
    # ========================================================

    def draw_ee_marker(self):
        # Visualization only: does not modify physics or camera observations.
        if self.scene.ngeom >= self.scene.maxgeom:
            return

        mujoco.mjv_initGeom(
            self.scene.geoms[self.scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, EE_MARKER_RADIUS, dtype=np.float64),
            self.data.site_xpos[self.ee_site_id].copy(),
            np.eye(3).flatten(),
            np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
        )
        self.scene.ngeom += 1


    def render(self):

        # Restore interactive OpenGL context
        glfw.make_context_current(self.window)

        # Explicitly select the onscreen framebuffer
        mujoco.mjr_setBuffer(
            mujoco.mjtFramebuffer.mjFB_WINDOW,
            self.context,
        )

        width, height = glfw.get_framebuffer_size(
            self.window
        )

        if width <= 0 or height <= 0:
            return

        viewport = mujoco.MjrRect(
            0,
            0,
            width,
            height,
        )

        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.options,
            None,
            self.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )

        self.draw_ee_marker()

        mujoco.mjr_render(
            viewport,
            self.scene,
            self.context,
        )

        self.draw_overlay(viewport)

        glfw.swap_buffers(self.window)


    # ========================================================
    # 20. MAIN SIMULATION LOOP
    # ========================================================

    def run(self):

        print("\nInteractive simulation started")

        next_control_time = time.perf_counter()

        while not glfw.window_should_close(
            self.window
        ):

            glfw.poll_events()

            if self.reset_requested:

                self.reset_environment()

                next_control_time = (
                    time.perf_counter()
                )

            current_time = time.perf_counter()

            # Physics control at 20 Hz
            if not self.paused:

                if current_time >= next_control_time:

                    self.simulation_step()

                    next_control_time += CONTROL_DT

                    # Avoid accumulating delayed commands
                    now = time.perf_counter()

                    if next_control_time < now:

                        next_control_time = now

            else:

                next_control_time = current_time

            # Render independently of control frequency
            self.render()


    # ========================================================
    # 21. CLEANUP
    # ========================================================

    def close(self):

        if self.window is not None:

            glfw.make_context_current(
                self.window
            )

        if self.context is not None:

            self.context.free()
            self.context = None

        if self.env is not None:

            self.env.close()
            self.env = None

        if self.window is not None:

            glfw.destroy_window(
                self.window
            )

            self.window = None

        glfw.terminate()

        print("Simulation closed")


# ============================================================
# 22. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    simulator = None

    try:

        simulator = SawyerSimulator()

        simulator.run()

    except KeyboardInterrupt:

        print("\nSimulation interrupted")

    finally:

        if simulator is not None:

            simulator.close()