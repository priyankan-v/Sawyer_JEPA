import time
from pathlib import Path

import numpy as np
from PIL import Image

from environments.nut_assembly import create_environment


OUTPUT_DIR = Path("outputs/environment_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONTROL_FREQ = 20
HORIZON = 600


env = create_environment(
    render=True,
    camera_obs=True,
    camera_size=256,
    control_freq=CONTROL_FREQ,
    horizon=HORIZON,
    seed=42,
)


try:

    obs = env.reset()

    # ----------------------------------------
    # Environment information
    # ----------------------------------------

    print("\n========== ENVIRONMENT ==========")

    print("Environment:", type(env).__name__)
    print("Control frequency:", env.control_freq)
    print("Action dimension:", env.action_dim)
    print("Episode horizon:", env.horizon)

    low, high = env.action_spec

    print("Action lower limits:", low)
    print("Action upper limits:", high)

    # ----------------------------------------
    # Observations
    # ----------------------------------------

    print("\n========== OBSERVATIONS ==========")

    for name, value in obs.items():

        value = np.asarray(value)

        print(
            f"{name:40s}",
            f"Shape: {str(value.shape):20s}",
            f"Type: {value.dtype}",
        )

    # ----------------------------------------
    # Native MuJoCo model
    # ----------------------------------------

    model = env.sim.model._model
    data = env.sim.data._data

    print("\n========== MODEL ==========")

    print("Bodies:", model.nbody)
    print("Joints:", model.njnt)
    print("Actuators:", model.nu)
    print("Sensors:", model.nsensor)
    print("Cameras:", model.ncam)
    print("Physics timestep:", model.opt.timestep)

    # ----------------------------------------
    # Available cameras
    # ----------------------------------------

    print("\n========== CAMERAS ==========")

    for i in range(model.ncam):

        print(i, model.camera(i).name)

    # ----------------------------------------
    # Save initial camera images
    # ----------------------------------------

    for name, value in obs.items():

        if name.endswith("_image"):

            image = Image.fromarray(
                np.asarray(value, dtype=np.uint8)
            )

            path = OUTPUT_DIR / f"{name}.png"

            image.save(path)

            print("Saved:", path)

    # ----------------------------------------
    # Simulation loop
    # ----------------------------------------

    print("\nStarting simulation...\n")

    for step in range(HORIZON):

        start = time.perf_counter()

        action = np.zeros(env.action_dim)

        # Gripper opening and closing
        action[-1] = (
            -1.0 if (step // 60) % 2 == 0 else 1.0
        )

        obs, reward, done, info = env.step(action)

        env.render()

        if step % CONTROL_FREQ == 0:

            print(
                f"Step: {step:04d} | "
                f"Time: {data.time:.3f} s | "
                f"Reward: {reward:.4f}"
            )

        if done:
            print("Episode completed")
            break

        elapsed = time.perf_counter() - start

        time.sleep(
            max(0.0, 1.0 / CONTROL_FREQ - elapsed)
        )

except KeyboardInterrupt:

    print("Simulation interrupted")

finally:

    env.close()