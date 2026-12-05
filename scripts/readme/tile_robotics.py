# The Unitree G1 scene, the reference motions and the SONIC actor weights
# are the ones `examples/sonic` downloads to `~/.keras/paz/models/sonic`.
import argparse
import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import mujoco
import numpy as np
import paz
from paz.models.foundation.sonic import pretrained

from style import GROUND, TILE_SIZE, downsample

sys.path.append(str(Path(__file__).parents[2] / "examples" / "sonic"))
import simulation

CONTROL_DECIMATION = 4


def render_motion_strip(H, W, motion_name, frames, spacing):
    model = build_plant(pretrained.fetch_scene_assets())
    clips = simulation.load_motion_set(pretrained.fetch_motion_assets())
    clip = next(clip for clip in clips if clip.name == motion_name)
    states = track_motion(model, pretrained.SONIC(), clip, frames)
    states = [place(model, *args) for args in zip(states, spacing)]
    image = render_states(model, states, (2 * H, 2 * W))
    return downsample(paz.image.normalize(image), (H, W))


def build_plant(scene_path):
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    model.opt.timestep = 0.005
    floor = model.geom("floor").id
    model.geom_matid[floor] = -1
    model.geom_rgba[floor] = np.append(paz.to_numpy(GROUND), 1.0)
    model.light_dir[0] = np.array([0.2, 0.3, -1.0])
    model.light_diffuse[0] = 0.4
    model.vis.headlight.ambient = 0.5
    model.vis.headlight.diffuse = 0.3
    model.vis.map.shadowclip = 4.0
    model.vis.quality.shadowsize = 8192
    model.vis.global_.offwidth = 2048
    model.vis.global_.offheight = 2048
    return model


def track_motion(model, sonic, clip, frames):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    joints = simulation.find_joint_addresses(model)
    stand_up(model, data, joints, 150)
    heading_args = data.qpos[3:7].copy(), clip.body_quat[0, 0]
    heading = simulation.compute_heading_state(*heading_args)
    policy = build_policy(sonic, clip, heading, joints)
    action = np.zeros(simulation.NUM_JOINTS, np.float32)
    history = simulation.build_history_buffer()
    for _ in range(100):
        action = policy(data, history, action, 0, False)
        step(model, data, joints, action, 1.0)
    states = []
    for frame in range(max(frames) + 1):
        action = policy(data, history, action, frame, True)
        step(model, data, joints, action, 0.0)
        if frame in frames:
            states.append(copy.copy(data))
    return states


def stand_up(model, data, joints, num_ticks):
    start = data.qpos[joints.body_qpos].astype(np.float32)
    for ratio in np.linspace(0.0, 1.0, num_ticks, dtype=np.float32):
        targets = (1.0 - ratio) * start + ratio * simulation.DEFAULT_ANGLES
        step_plant(model, data, joints, targets, 1.0)


def build_policy(sonic, clip, heading, joints):
    def call_actor(encoder_obs, policy_tail):
        inputs = {"encoder_obs": encoder_obs, "policy_obs_tail": policy_tail}
        return sonic.actor(inputs, training=False)

    actor = jax.jit(call_actor)

    def policy(data, history, last_action, frame, play):
        base = data.qpos[3:7], data.qvel[3:6]
        joint_state = data.qpos[joints.body_qpos], data.qvel[joints.body_dof]
        args = *base, *joint_state, last_action
        history.append(simulation.build_history_entry_from_state(*args))
        args = sonic.layout, "g1", clip, frame, play, base[0], heading
        encoder_obs = simulation.build_encoder_obs(*args)
        policy_tail = simulation.build_policy_tail(sonic.layout, history)
        return np.asarray(actor(encoder_obs, policy_tail))[0]

    return policy


def step(model, data, joints, action, support):
    targets = simulation.compute_action_targets(action)
    step_plant(model, data, joints, targets, support)


def step_plant(model, data, joints, targets, support):
    pelvis = model.body("pelvis").id
    for _ in range(CONTROL_DECIMATION):
        simulation.apply_support_force(model, data, pelvis, support)
        joint_state = data.qpos[joints.body_qpos], data.qvel[joints.body_dof]
        torques = simulation.compute_pd_torque(targets, *joint_state)
        data.ctrl[joints.body_actuator] = torques
        hand_state = data.qpos[joints.hand_qpos], data.qvel[joints.hand_dof]
        hand_torques = simulation.compute_hand_pd_torque(*hand_state)
        data.ctrl[joints.hand_actuator] = hand_torques
        mujoco.mj_step(model, data)


def place(model, state, position):
    state.qpos[:2] = position
    mujoco.mj_forward(model, state)
    return state


def render_states(model, states, shape):
    renderer = mujoco.Renderer(model, *shape)
    option, perturbation = mujoco.MjvOption(), mujoco.MjvPerturb()
    option.sitegroup[:] = 0
    renderer.update_scene(states[0], build_camera(), option)
    args = option, perturbation, mujoco.mjtCatBit.mjCAT_DYNAMIC
    for state in states[1:]:
        mujoco.mjv_addGeoms(model, state, *args, renderer.scene)
    image = renderer.render()
    renderer.close()
    return image


def build_camera():
    camera = mujoco.MjvCamera()
    camera.lookat = np.array([0.0, 0.05, 0.68])
    camera.distance, camera.azimuth, camera.elevation = 2.6, 180.0, -32.0
    return camera


if __name__ == "__main__":
    description = "Render the README robotics and control tile"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=TILE_SIZE[1])
    parser.add_argument("--height", type=int, default=TILE_SIZE[0])
    parser.add_argument("--motion", default="neutral_kick_R_001__A543")
    parser.add_argument("--frames", type=int, nargs=3, default=(25, 54, 110))
    parser.add_argument("--output", default="tile_robotics.png")
    args = parser.parse_args()
    spacing = [(0.0, 0.7), (0.0, 0.0), (0.0, -0.7)]
    args = args.height, args.width, args.motion, args.frames, spacing
    paz.image.write(parser.parse_args().output, render_motion_strip(*args))
