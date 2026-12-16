import time

import glfw
import mujoco
import numpy as np

import robosuite as suite
import robosuite.macros as macros

from robosuite.controllers import load_composite_controller_config


# ============================================================
# 1. CONFIGURATION
# ============================================================

# ENVIRONMENT = "NutAssemblySquare"
ENVIRONMENT = "Lift"
ROBOT = "Sawyer"
GRIPPER = "RethinkGripper"

WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 1000

CONTROL_FREQ = 20
CONTROL_DT = 1.0 / CONTROL_FREQ

POSITION_SENSITIVITY = 1.0
ROTATION_SENSITIVITY = 0.5

MIN_SENSITIVITY = 0.025
MAX_SENSITIVITY = 1.0

ENABLE_CAMERA_OBS = False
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
                0.01, 0.01, 0.01,
                0.10, 0.10, 0.10
            ],

            "output_min": [
                -0.01, -0.01, -0.01,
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
            use_camera_obs=ENABLE_CAMERA_OBS,

            camera_names=[
                "agentview",
                "robot0_eye_in_hand",
            ],

            camera_heights=CAMERA_HEIGHT,
            camera_widths=CAMERA_WIDTH,
            camera_depths=False,

            use_object_obs=True,

            control_freq=CONTROL_FREQ,
            horizon=600,
            ignore_done=True,

            hard_reset=False,
            reward_shaping=True,
        )

        self.obs = self.env.reset()

        controller = (
            self.env.robots[0]
            .composite_controller
            .part_controllers["right"]
        )

        print("\n========== CONTROLLER SETTINGS ==========")

        for name in [
            "name",
            "input_type",
            "input_ref_frame",
            "_goal_update_mode",
            "uncouple_pos_ori",
            "kp",
            "kd",
            "output_min",
            "output_max",
            "ref_name",
        ]:
            print(
                f"{name}:",
                getattr(controller, name, "Not available")
            )

        print("=========================================")

        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data

        self.action_low, self.action_high = (
            self.env.action_spec
        )

        if self.env.action_dim != 7:

            raise RuntimeError(
                f"Expected 7 action dimensions, "
                f"received {self.env.action_dim}"
            )

        self.update_camera_observations()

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

            # Cartesian rotation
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

        self.external_image = self.obs[
            "agentview_image"
        ]

        self.wrist_image = self.obs[
            "robot0_eye_in_hand_image"
        ]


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

        self.update_camera_observations()

        print("Environment reset")


    # ========================================================
    # 17. PHYSICS AND ROBOT CONTROL
    # ========================================================

    def simulation_step(self):

        action = self.get_action()

        controller = (
            self.env.robots[0]
            .composite_controller
            .part_controllers["right"]
        )

        controller.initial_joint = controller.joint_pos.copy()

        if np.any(np.abs(action[3:6]) > 0):
            print(
                "Rotation:", np.round(action[3:6], 3),
                "| EE position:", np.round(controller.ref_pos, 5),
                "| Linear velocity:", np.round(controller.ref_pos_vel, 5),
                "| Angular velocity:", np.round(controller.ref_ori_vel, 5),
            )

        # controller._goal_update_mode = "desired"

        # print(
        #     f"Y action: {action[1]:+.3f} | "
        #     f"Y position: {controller.ref_pos[1]:.5f} | "
        #     f"Y velocity: {controller.ref_pos_vel[1]:+.5f}"
        # )

        (
            self.obs,
            self.reward,
            done,
            info,
        ) = self.env.step(action)

        self.step += 1

        self.success = bool(
            self.env._check_success()
        )

        self.update_camera_observations()

        # Future dataset recorder:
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
            "U/J : X rotation\n"
            "I/K : Y rotation\n"
            "O/L : Z rotation\n"
            "G   : Gripper\n"
            "P   : Pause / Resume\n"
            "R   : Reset\n"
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

    def render(self):

        # Robosuite's offscreen renderer may change the
        # active OpenGL context during env.step().
        # Restore our interactive window context.

        glfw.make_context_current(
            self.window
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