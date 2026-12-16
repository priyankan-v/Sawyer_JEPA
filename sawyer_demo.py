import robosuite as suite
import numpy as np
import time

# Create simulation environment
env = suite.make(
    env_name="Lift",
    robots="Sawyer",
    gripper_types="RethinkGripper",
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    render_camera="agentview",
    control_freq=20,
    ignore_done=True,
)

# Initialize simulation
env.reset()

print("Sawyer initialized successfully")
print("Action dimension:", env.action_dim)

# Access MuJoCo model and data
model = env.sim.model
data = env.sim.data

print("Number of joints:", model.njnt)
print("Number of actuators:", model.nu)

# Simulation loop
step = 0

try:
    while True:

        start = time.perf_counter()

        action = np.zeros(env.action_dim)

        # Open and close the gripper every 3 seconds
        if (step // 60) % 2 == 0:
            action[-1] = -1.0
        else:
            action[-1] = 1.0

        env.step(action)
        env.render()

        step += 1

        elapsed = time.perf_counter() - start
        time.sleep(max(0, 0.05 - elapsed))

except KeyboardInterrupt:
    print("Simulation stopped")

finally:
    env.close()
