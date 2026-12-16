import robosuite as suite
import robosuite.macros as macros

from robosuite.controllers import load_composite_controller_config


macros.IMAGE_CONVENTION = "opencv"


def create_environment(
    render=True,
    camera_obs=True,
    camera_size=256,
    control_freq=20,
    horizon=600,
    seed=None,
):

    controller_config = load_composite_controller_config(
        controller="BASIC",
        robot="Sawyer",
    )

    env = suite.make(

        # Environment
        env_name="NutAssemblySquare",

        # Robot
        robots="Sawyer",
        gripper_types="RethinkGripper",
        controller_configs=controller_config,

        # Interactive visualization
        has_renderer=render,
        renderer="mjviewer",
        render_camera=None,

        # Offscreen rendering
        has_offscreen_renderer=camera_obs,
        use_camera_obs=camera_obs,

        # Dataset cameras
        camera_names=[
            "agentview",
            "robot0_eye_in_hand",
        ],

        camera_heights=camera_size,
        camera_widths=camera_size,
        camera_depths=False,

        # Object states
        use_object_obs=True,

        # Simulation parameters
        control_freq=control_freq,
        horizon=horizon,
        ignore_done=False,

        # Task parameters
        reward_shaping=True,
        seed=seed,
    )

    return env