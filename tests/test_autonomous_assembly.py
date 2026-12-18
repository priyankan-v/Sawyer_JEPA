"""Headless tests for assembly, recovery and the viewer lifecycle."""

from collections import deque
from contextlib import closing
from unittest.mock import MagicMock

import numpy as np
import pytest
from robosuite.utils import RandomizationError
from scipy.spatial.transform import Rotation

from controllers.assembly_geometry import Pose, Workspace, square_alignment
from controllers.nut_assembly import (
    Assembly,
    AssemblyConfig,
    insertion_targets,
    run_episode,
)
from controllers.sawyer_motion import blended_path, limit_joint_steps
from environments.nut_assembly import (
    MIN_NUT_DISTANCE,
    MIN_PEG_DISTANCE,
    create_environment,
)


def make_env(*, random_pole=False, render=False):
    return create_environment(
        render=render,
        camera_obs=False,
        control_freq=25,
        horizon=1200,
        seed=0,
        autonomous=True,
        random_pole=random_pole,
    )


@pytest.fixture
def env():
    with closing(make_env()) as simulation:
        yield simulation


@pytest.mark.parametrize("random_pole", [False, True])
def test_rendered_episodes_keep_the_view(random_pole, monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr("mujoco.viewer.launch_passive", launch)
    window = launch.return_value
    with closing(make_env(render=True, random_pole=random_pole)) as env:
        env.horizon = 2
        assert run_episode(env).steps == 2
        first = Workspace(env)
        nut = first.hole
        window.cam.lookat = [0.1, 0.15, 0.84]
        window.cam.azimuth = 132
        window.cam.elevation = -34
        window.cam.distance = 1.45

        assert run_episode(env).steps == 2
        second = Workspace(env)
        assert second.model is first.model and second.data is first.data
        assert not np.allclose(second.hole.pos, nut.pos)
        for before, after in zip(first.peg_xy, second.peg_xy):
            moved = not np.allclose(before, after)
            assert moved == random_pole
        launch.assert_called_once()
        window.close.assert_not_called()
        assert window.cam.lookat == [0.1, 0.15, 0.84]
        assert window.cam.azimuth == 132
        assert window.cam.elevation == -34
        assert window.cam.distance == 1.45
    window.close.assert_called_once()


def test_fixed_pegs_and_seeded_replay(env):
    with (
        closing(make_env(random_pole=True)) as randomized,
        closing(make_env(random_pole=True)) as replay,
    ):
        for _ in range(3):
            env.reset()
            randomized.reset()
            replay.reset()
            fixed = Workspace(env)
            scene = Workspace(randomized)
            repeated = Workspace(replay)
            np.testing.assert_allclose(scene.hole.pos, repeated.hole.pos)
            np.testing.assert_allclose(scene.hole.rot, repeated.hole.rot)
            np.testing.assert_allclose(scene.peg_xy, repeated.peg_xy)
            np.testing.assert_allclose(
                fixed.peg_xy, [[0.23, 0.1], [0.23, -0.1]]
            )
            np.testing.assert_allclose(scene.peg.rot, fixed.peg.rot)
            assert scene.peg.pos[2] == fixed.peg.pos[2]


def test_full_table_sampling_keeps_pegs_and_nut_apart():
    positions = []
    with closing(make_env(random_pole=True)) as env:
        for _ in range(20):
            env.reset()
            scene = Workspace(env)
            nut = scene.hole.pos[:2]
            square, round_peg = scene.peg_xy
            assert np.linalg.norm(square - round_peg) >= MIN_PEG_DISTANCE
            assert np.linalg.norm(square - nut) >= MIN_NUT_DISTANCE
            assert np.linalg.norm(round_peg - nut) >= MIN_NUT_DISTANCE
            assert scene.fits_table(scene.hole)
            assert np.all(abs(round_peg) + 0.02 <= env.half_table)
            seat, _ = next(insertion_targets(scene, AssemblyConfig()))
            assert scene.fits_table(seat)
            positions.append([nut, square, round_peg])
    for xy in np.array(positions).transpose(1, 0, 2):
        assert np.all(np.ptp(xy, axis=0) > 0.4)
        assert len(np.unique(np.sign(xy), axis=0)) == 4


def test_impossible_nut_placement_is_bounded(env):
    edge = env.half_table[0]
    env.square_sampler.x_range = (edge, edge)
    with pytest.raises(RandomizationError, match="safe assembly layout"):
        env.reset()


def test_assembly_follows_random_pole_across_episodes():
    with closing(make_env(random_pole=True)) as simulation:
        for _ in range(2):
            result = run_episode(simulation)
            assert result.success and result.task_success, result
            scene = Workspace(simulation)
            peg = scene.data.xpos[simulation.peg1_body_id]
            np.testing.assert_allclose(scene.hole.pos[:2], peg[:2], atol=0.001)
            assert scene.contacts().table
            assert result.alignment.clearance > 0


def test_square_fit_accounts_for_peg_frame_and_symmetry():
    peg = Pose(
        np.array([0.1, 0.2, 0.3]), Rotation.from_euler("z", 0.4).as_matrix()
    )
    opening = np.array([0.022, 0.022])
    size = np.array([0.016, 0.016, 0.1])

    def fit(offset, angle):
        rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        hole = peg.compose(Pose(np.array([offset, 0, 0.04]), rotation))
        return square_alignment(hole, peg, opening, 0.01, size)

    for angle in (0, 90, 180, 270):
        aligned = fit(0, angle)
        assert aligned.yaw == pytest.approx(0)
        assert aligned.depth == pytest.approx(0.07)
        assert aligned.clearance == pytest.approx(0.006)

    assert fit(0.007, 0).clearance < 0
    assert fit(0, 45).clearance < 0


def test_random_resets_finish_at_neutral_with_unsupported_nut(env):
    initial = []
    for _ in range(2):
        env.reset()
        task = Assembly(env, AssemblyConfig())
        initial.append(task.scene.hole)
        assert task.home_error < 1e-8
        result = task.run()
        assert result.success, result
        assert result.task_success and env._check_success()
        assert result.alignment.clearance > 0
        assert result.alignment.lateral < 0.001
        assert result.home_error < task.config.home_tolerance
        assert task.contacts.table and not task.contacts.touching
        assert task.open and task.scene.settled
    assert not np.allclose(initial[0].pos, initial[1].pos)
    assert initial[0].angle_to(initial[1]) > 0.01


def test_original_165_degree_grasp_avoids_singularity(env):
    sampler = env.placement_initializer.samplers["SquareNutSampler"]
    sampler.x_range = (-0.115, -0.115)
    sampler.y_range = (0.11, 0.11)
    sampler.rotation = np.deg2rad(165)
    result = run_episode(env)
    assert result.success, result


def test_approach_clears_round_peg_under_open_jaws(env):
    env.reset()
    scene = Workspace(env)
    angle = -1.2454 / 2
    scene.nut_joint.qpos[:2] = [0.0273, 0.2798]
    scene.nut_joint.qpos[3:] = [np.cos(angle), 0, 0, np.sin(angle)]
    scene.model.body_pos[env.peg1_body_id, :2] = [0.0439, -0.0556]
    scene.model.body_pos[env.peg2_body_id, :2] = [-0.0705, 0.1412]
    env.sim.forward()
    task = Assembly(env, AssemblyConfig())
    grasp = next(task.scene.grasp_poses())
    above = task.scene.pregrasp(grasp, task.config.pregrasp_gap)
    assert above.pos[2] - task.scene.tip_reach > task.scene.obstacle_height
    result = task.run()
    assert result.success, result


def test_blend_finishes_wrist_rotation_before_final_descent():
    cfg = AssemblyConfig()
    dt = 0.04
    up = np.array([0, 0, 1])
    free = Pose(np.array([0.2, 0, 0.18]), np.eye(3))
    low = Pose(np.zeros(3), Rotation.from_euler("z", 1.2).as_matrix())
    above = low.shifted(up * cfg.pregrasp_gap)
    points, rotations, fraction = blended_path(
        free, above, low, up, cfg.approach_speed, cfg, dt
    )
    stroke = int((len(points) - 1) * fraction)
    np.testing.assert_allclose(points[0], free.pos)
    np.testing.assert_allclose(points[-1], low.pos, atol=1e-12)
    np.testing.assert_allclose(points[-stroke:, :2], 0, atol=1e-12)
    assert np.max(abs(rotations[-stroke:] - low.rot)) < 1e-12
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) / dt
    assert max(speeds) <= cfg.free_speed
    assert max(speeds[-stroke:]) <= cfg.approach_speed
    assert min(speeds[6:-6]) > 0.02


def record_motion(task, monkeypatch):
    step = task.step
    grips = [task.scene.grip.pos]
    holes = [task.scene.hole.pos]
    references = [task.arm.reference.copy()]
    starts = {}

    def record_step():
        starts.setdefault(task.state, len(grips) - 1)
        step()
        grips.append(task.scene.grip.pos)
        holes.append(task.scene.hole.pos)
        references.append(task.arm.reference.copy())

    monkeypatch.setattr(task, "step", record_step)
    result = task.run()
    assert result.success, result
    return starts, np.array(grips), np.array(holes), np.array(references)


def test_blends_keep_moving_and_protect_vertical_travel(env, monkeypatch):
    env.reset()
    task = Assembly(env, AssemblyConfig())
    starts, points, _, references = record_motion(task, monkeypatch)
    speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) / task.arm.dt
    for state in ("lower to handle", "clear peg", "return to neutral"):
        index = starts[state]
        assert min(speeds[index - 2 : index + 2]) > 0.015

    for start, end in (
        ("lower to handle", "close and verify"),
        ("withdraw vertically", "clear peg"),
    ):
        stroke = points[starts[start] : starts[end] + 1]
        drift = np.linalg.norm(stroke[:, :2] - stroke[-1, :2], axis=1)
        assert max(drift) < task.config.motion_tolerance
    for path in (
        references[starts["pregrasp"] : starts["close and verify"] + 1],
        references[starts["vertical lift"] : starts["insert"] + 1],
        references[starts["withdraw vertically"] :],
    ):
        peak = np.max(abs(np.diff(path, axis=0))) / task.arm.dt
        assert peak <= task.config.joint_speed + 1e-9
        slower = limit_joint_steps(path, peak * task.arm.dt / 2)
        np.testing.assert_allclose(
            slower[[0, -1]], [path[0], path[-1]], atol=1e-12
        )
        assert np.max(abs(np.diff(slower, axis=0))) <= peak * task.arm.dt / 2


@pytest.mark.parametrize("random_pole", [False, True])
def test_continuous_carry_and_faster_insertion(random_pole, monkeypatch):
    with closing(make_env(random_pole=random_pole)) as simulation:
        simulation.reset()
        task = Assembly(simulation, AssemblyConfig())
        scene = task.scene
        starts, _, points, _ = record_motion(task, monkeypatch)
        lift = starts["vertical lift"]
        transfer = starts["transfer"]
        align = starts["align"]
        insert = starts["insert"]
        release = starts["release"]
        assert lift < transfer < align < insert < release
        drift = points[lift:transfer, :2] - points[lift, :2]
        assert np.max(np.linalg.norm(drift, axis=1)) < 0.001
        assert np.min(points[transfer:align] @ scene.up) >= task.clear_height
        speeds = np.linalg.norm(np.diff(points, axis=0), axis=1) / task.arm.dt
        assert min(speeds[transfer - 2 : align + 2]) > 0.015

        hover = scene.top + scene.axis * (
            scene.half_height + task.config.hover_gap
        )
        assert (
            np.linalg.norm(points[insert] - hover)
            < task.config.motion_tolerance
        )
        assert (release - insert) * task.arm.dt < 2.5
        assert max(speeds[insert:release]) > 0.1
        assert speeds[release - 1] < 0.01
        assert task.contacts.table and not task.contacts.touching


@pytest.mark.parametrize(
    ("vertical", "turn"),
    [("vertical lift", "transfer"), ("withdraw vertically", "clear peg")],
)
def test_turn_waits_for_clearance_if_arm_lags(
    env, monkeypatch, vertical, turn
):
    env.reset()
    task = Assembly(env, AssemblyConfig())
    scene = task.scene
    step = env.step
    delayed = deque()
    previous = None
    held = False

    def delay_arm(action):
        nonlocal previous, held
        if task.state == vertical:
            if not delayed:
                delayed.extend([action] * 3)
            if np.array_equal(action, previous):
                held = True
            previous = action
        elif task.state == turn and previous is not None:
            if turn == "transfer":
                height = scene.hole.pos @ scene.up
            else:
                height = scene.grip.pos @ scene.up - scene.tip_reach
            assert height >= task.clear_height
            previous = None
        if delayed:
            delayed.append(action)
            action = delayed.popleft()
        return step(action)

    monkeypatch.setattr(env, "step", delay_arm)
    result = task.run()
    assert result.success, result
    assert held


def test_failed_grasp_and_peg_resistance_trigger_recovery(env, monkeypatch):
    env.reset()
    task = Assembly(env, AssemblyConfig())
    step = env.step
    contacts = Workspace.contacts
    obstruction_depth = None
    retracted = False

    def miss_first_grasp(action):
        if task.state == "close and verify" and task.grasp_retries == 0:
            action[-1] = -1
        return step(action)

    def resist_once(scene):
        nonlocal obstruction_depth, retracted
        reading = contacts(scene)
        if task.state == "insert" and obstruction_depth is None:
            depth = scene.alignment().depth
            if depth > 0.01:
                reading.peg = task.config.max_peg_force + 1
                obstruction_depth = depth
        if (
            task.state == "retract"
            and scene.alignment().depth < obstruction_depth - 0.005
        ):
            retracted = True
        return reading

    monkeypatch.setattr(env, "step", miss_first_grasp)
    monkeypatch.setattr(Workspace, "contacts", resist_once)
    result = task.run()
    assert result.success, result
    assert result.grasp_retries == result.insertion_retries == 1
    assert retracted
    assert result.peak_peg_force > task.config.max_peg_force


def test_measured_lateral_drift_triggers_realignment(env, monkeypatch):
    env.reset()
    task = Assembly(env, AssemblyConfig())
    tool_target = task.tool_target
    max_offset = 0.0

    def biased_target(hole):
        nonlocal max_offset
        target = tool_target(hole)
        if task.state == "insert" and task.insertion_retries == 0:
            # Bias the commanded path, leaving all feedback unmodified.
            return target.shifted(0.015 * task.scene.peg.rot[:, 0])
        if task.state == "retract":
            max_offset = max(max_offset, task.scene.alignment().lateral)
        return target

    monkeypatch.setattr(task, "tool_target", biased_target)
    result = task.run()
    assert result.success, result
    assert result.insertion_retries == 1
    assert max_offset > task.config.lateral_tolerance
    assert result.alignment.lateral < task.config.lateral_tolerance


def test_short_horizon_stops_without_stepping_past_done(env):
    env.horizon = 2
    result = run_episode(env)
    assert not result.success
    assert result.steps == env.horizon
    assert result.reason == "episode horizon reached"
