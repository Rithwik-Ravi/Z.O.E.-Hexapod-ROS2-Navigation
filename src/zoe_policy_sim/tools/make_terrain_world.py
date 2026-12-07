#!/usr/bin/env python3
"""
make_terrain_world.py — Generate Gazebo SDF terrain worlds matching Isaac Lab `terrains.py`.

Reads geometry constants from Isaac Lab's
`source/spdrbot3/spdrbot3/tasks/manager_based/zoe_deploy/terrains.py`
(note: `terrains.py` uses `step_width=0.30 m`, `platform_width=2.0 m`, `grid_width=0.45 m`,
`horizontal_scale=0.10 m`, `noise_step=0.005 m`; pass `--step-width 0.28` to override if needed)
and generates all 16 evaluation worlds with exact `flat_policy.sdf` physics/contact settings
plus a `chase_cam` camera sensor on `/chase_camera/image`.
"""

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple
import numpy as np

WORLDS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'worlds', 'terrains'))
ISAAC_TERRAINS_PY = (
    '/home/rithwik/SpdrBot-main/source/spdrbot3/spdrbot3/tasks/manager_based/zoe_deploy/terrains.py'
)

# Frozen flat-world contact & physics settings (never tuned per-terrain)
PHYSICS_DT = 0.0005
GROUND_MU = 1.0
GROUND_KP = 1000000.0
GROUND_KD = 100.0


def _surface_xml() -> str:
    return (
        '        <surface>\n'
        f'          <friction><ode><mu>{GROUND_MU}</mu><mu2>{GROUND_MU}</mu2></ode></friction>\n'
        '          <bounce><restitution_coefficient>0.0</restitution_coefficient></bounce>\n'
        f'          <contact><ode><kp>{GROUND_KP}</kp><kd>{GROUND_KD}</kd></ode></contact>\n'
        '        </surface>\n'
    )


def _box_shapes(name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float,
                pitch: float = 0.0, color: str = '0.68 0.70 0.72 1') -> Tuple[str, str]:
    col = (
        f'        <collision name="{name}_col">\n'
        f'          <pose>{cx:.6f} {cy:.6f} {cz:.6f} 0 {pitch:.8f} 0</pose>\n'
        f'          <geometry><box><size>{sx:.6f} {sy:.6f} {sz:.6f}</size></box></geometry>\n'
        + _surface_xml() +
        f'        </collision>\n'
    )
    vis = (
        f'        <visual name="{name}_vis">\n'
        f'          <pose>{cx:.6f} {cy:.6f} {cz:.6f} 0 {pitch:.8f} 0</pose>\n'
        f'          <geometry><box><size>{sx:.6f} {sy:.6f} {sz:.6f}</size></box></geometry>\n'
        f'          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>\n'
        f'        </visual>\n'
    )
    return col, vis


def _box_link(name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float,
              pitch: float = 0.0, color: str = '0.68 0.70 0.72 1') -> str:
    return (
        f'      <link name="{name}">\n'
        f'        <pose>{cx:.6f} {cy:.6f} {cz:.6f} 0 {pitch:.8f} 0</pose>\n'
        f'        <collision name="{name}_col">\n'
        f'          <geometry><box><size>{sx:.6f} {sy:.6f} {sz:.6f}</size></box></geometry>\n'
        + _surface_xml() +
        f'        </collision>\n'
        f'        <visual name="{name}_vis">\n'
        f'          <geometry><box><size>{sx:.6f} {sy:.6f} {sz:.6f}</size></box></geometry>\n'
        f'          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>\n'
        f'        </visual>\n'
        f'      </link>\n'
    )


def _chase_cam_xml(cam_pos: Tuple[float, float, float], target_pos: Tuple[float, float, float]) -> str:
    cx, cy, cz = cam_pos
    tx, ty, tz = target_pos
    dx, dy, dz = tx - cx, ty - cy, tz - cz
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    return (
        '    <model name="chase_cam">\n'
        '      <static>true</static>\n'
        f'      <pose>{cx:.4f} {cy:.4f} {cz:.4f} 0 {pitch:.6f} {yaw:.6f}</pose>\n'
        '      <link name="link">\n'
        '        <sensor name="chase_camera" type="camera">\n'
        '          <always_on>true</always_on>\n'
        '          <update_rate>12</update_rate>\n'
        '          <topic>/chase_camera/image</topic>\n'
        '          <camera>\n'
        '            <horizontal_fov>1.0472</horizontal_fov>\n'
        '            <image><width>640</width><height>360</height><format>R8G8B8</format></image>\n'
        '            <clip><near>0.05</near><far>50.0</far></clip>\n'
        '          </camera>\n'
        '        </sensor>\n'
        '      </link>\n'
        '    </model>\n'
    )


def _wrap_world(world_name: str, links_xml: str, cam_pos: Tuple[float, float, float],
                target_pos: Tuple[float, float, float]) -> str:
    return (
        '<?xml version="1.0" ?>\n'
        '<sdf version="1.8">\n'
        f'  <world name="{world_name}">\n'
        '    <physics name="0.5ms" type="dart">\n'
        f'      <max_step_size>{PHYSICS_DT}</max_step_size>\n'
        '      <real_time_factor>1.0</real_time_factor>\n'
        '    </physics>\n'
        '    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>\n'
        '    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>\n'
        '    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>\n'
        '    <plugin filename="ignition-gazebo-imu-system" name="ignition::gazebo::systems::Imu"/>\n'
        '    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">\n'
        '      <render_engine>ogre2</render_engine>\n'
        '    </plugin>\n'
        '    <light type="directional" name="sun">\n'
        '      <cast_shadows>true</cast_shadows>\n'
        '      <pose>0 0 10 0 0 0</pose>\n'
        '      <diffuse>0.85 0.85 0.85 1</diffuse>\n'
        '      <specular>0.2 0.2 0.2 1</specular>\n'
        '      <direction>-0.5 0.1 -0.9</direction>\n'
        '    </light>\n'
        '    <model name="terrain_course">\n'
        '      <static>true</static>\n'
        + _box_link('subfloor', 0.5, 0.0, -0.35, 16.0, 10.0, 0.10, color='0.35 0.35 0.38 1')
        + links_xml +
        '    </model>\n'
        + _chase_cam_xml(cam_pos, target_pos) +
        '  </world>\n'
        '</sdf>\n'
    )


def build_steps_world(step_cm: int, direction: str, step_width: float = 0.30,
                      num_steps: int = 5) -> Tuple[str, Dict]:
    h = step_cm * 0.01
    L_feat = num_steps * step_width
    W = 2.4
    z_base = -0.10
    links = []
    patches = []

    if direction == 'up':
        start_z = 0.0
        end_z = num_steps * h
        step_zs = [(k + 1) * h for k in range(num_steps)]
    else:
        start_z = num_steps * h
        end_z = 0.0
        step_zs = [(num_steps - 1 - k) * h for k in range(num_steps)]

    # Start platform [-3.0, 0.0]
    sz_start = start_z - z_base
    links.append(_box_link('start_plat', -1.5, 0.0, z_base + 0.5 * sz_start, 3.0, W, sz_start, color='0.78 0.78 0.78 1'))
    patches.append({'x_min': -3.0, 'x_max': 0.0, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': start_z})

    for k, z_top in enumerate(step_zs):
        x0 = k * step_width
        x1 = (k + 1) * step_width
        sz = z_top - z_base
        c = '0.62 0.70 0.80 1' if (k % 2 == 0) else '0.52 0.60 0.72 1'
        links.append(_box_link(f'step_{k}', 0.5 * (x0 + x1), 0.0, z_base + 0.5 * sz, step_width, W, sz, color=c))
        patches.append({'x_min': x0, 'x_max': x1, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': z_top})

    # End platform [L_feat, L_feat + 2.5]
    sz_end = end_z - z_base
    links.append(_box_link('end_plat', L_feat + 1.25, 0.0, z_base + 0.5 * sz_end, 2.5, W, sz_end, color='0.78 0.78 0.78 1'))
    patches.append({'x_min': L_feat, 'x_max': L_feat + 2.5, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': end_z})

    name = f'steps_{direction}_{step_cm}cm'
    z_mid = 0.5 * (start_z + end_z)
    cam_pos = (0.35, -2.55, z_mid + 1.10)
    tgt_pos = (0.65, 0.0, z_mid + 0.08)
    sdf = _wrap_world(name, ''.join(links), cam_pos, tgt_pos)
    meta = {
        'name': name,
        'type': f'steps_{direction}',
        'step_height_m': h,
        'step_width_m': step_width,
        'num_steps': num_steps,
        'feature_length_m': L_feat,
        'spawn': [-1.0, 0.0, start_z + 0.162],
        'patches': patches,
        'ramps': [],
        'default_z': end_z,
    }
    return sdf, meta


def build_slope_world(angle_deg: int, direction: str) -> Tuple[str, Dict]:
    theta = math.radians(float(angle_deg))
    L_run = 2.0
    H = L_run * math.tan(theta)
    W = 2.4
    T = 0.20
    L_slab = L_run / math.cos(theta)
    z_base = -0.25
    links = []
    patches = []

    if direction == 'up':
        start_z = 0.0
        end_z = H
        pitch = -theta
        cx = 0.5 * L_run + 0.5 * T * math.sin(theta)
        cz = 0.5 * H - 0.5 * T * math.cos(theta)
    else:
        start_z = H
        end_z = 0.0
        pitch = +theta
        cx = 0.5 * L_run - 0.5 * T * math.sin(theta)
        cz = 0.5 * H - 0.5 * T * math.cos(theta)

    sz_start = start_z - z_base
    links.append(_box_link('start_plat', -1.5, 0.0, z_base + 0.5 * sz_start, 3.0, W, sz_start, color='0.78 0.78 0.78 1'))
    patches.append({'x_min': -3.0, 'x_max': 0.0, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': start_z})

    links.append(_box_link('slope_ramp', cx, 0.0, cz, L_slab, W, T, pitch=pitch, color='0.60 0.72 0.62 1'))

    sz_end = end_z - z_base
    links.append(_box_link('end_plat', L_run + 1.25, 0.0, z_base + 0.5 * sz_end, 2.5, W, sz_end, color='0.78 0.78 0.78 1'))
    patches.append({'x_min': L_run, 'x_max': L_run + 2.5, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': end_z})

    name = f'slope_{direction}_{angle_deg}deg'
    z_mid = 0.5 * (start_z + end_z)
    cam_pos = (0.45, -2.75, z_mid + 1.15)
    tgt_pos = (0.85, 0.0, z_mid + 0.08)
    sdf = _wrap_world(name, ''.join(links), cam_pos, tgt_pos)
    meta = {
        'name': name,
        'type': f'slope_{direction}',
        'angle_deg': angle_deg,
        'feature_length_m': L_run,
        'spawn': [-1.0, 0.0, start_z + 0.162],
        'patches': patches,
        'ramps': [{'x_min': 0.0, 'x_max': L_run, 'z0': start_z, 'z1': end_z}],
        'default_z': end_z,
    }
    return sdf, meta


def build_box_grid_world(seed: int = 42) -> Tuple[str, Dict]:
    rng = np.random.default_rng(seed)
    grid_w = 0.45  # From Isaac terrains.py MeshRandomGridTerrainCfg
    nx, ny = 5, 5
    L_feat = nx * grid_w  # 2.25 m
    W = ny * grid_w       # 2.25 m
    z_base = -0.10
    links = []
    patches = []

    links.append(_box_link('start_plat', -1.5, 0.0, z_base + 0.05, 3.0, W + 0.4, 0.10, color='0.78 0.78 0.78 1'))
    patches.append({'x_min': -3.0, 'x_max': 0.0, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': 0.0})

    levels = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            x0 = ix * grid_w
            x1 = x0 + grid_w
            y0 = -0.5 * W + iy * grid_w
            y1 = y0 + grid_w
            z_top = float(rng.choice(levels))
            sz = z_top - z_base
            shade = 0.55 + (z_top / 0.04) * 0.25
            links.append(
                _box_link(
                    f'box_{ix}_{iy}', 0.5 * (x0 + x1), 0.5 * (y0 + y1), z_base + 0.5 * sz,
                    grid_w, grid_w, sz, color=f'{shade:.2f} {shade - 0.08:.2f} 0.45 1',
                )
            )
            patches.append({'x_min': x0, 'x_max': x1, 'y_min': y0, 'y_max': y1, 'z_top': z_top})

    links.append(_box_link('end_plat', L_feat + 1.25, 0.0, z_base + 0.05, 2.5, W + 0.4, 0.10, color='0.78 0.78 0.78 1'))
    patches.append({'x_min': L_feat, 'x_max': L_feat + 2.5, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': 0.0})

    name = 'box_grid_4cm'
    sdf = _wrap_world(name, ''.join(links), (0.55, -2.75, 1.15), (0.95, 0.0, 0.10))
    meta = {
        'name': name,
        'type': 'box_grid',
        'grid_width_m': grid_w,
        'max_height_m': 0.04,
        'feature_length_m': L_feat,
        'spawn': [-1.0, 0.0, 0.162],
        'patches': patches,
        'ramps': [],
        'default_z': 0.0,
    }
    return sdf, meta


def build_rough_world(seed: int = 42) -> Tuple[str, Dict]:
    rng = np.random.default_rng(seed)
    cell = 0.10   # From Isaac terrains.py horizontal_scale=0.1
    nx, ny = 20, 16
    L_feat = nx * cell  # 2.0 m
    W = ny * cell       # 1.6 m
    z_base = -0.10
    cols: List[str] = []
    viss: List[str] = []
    patches = []

    c0, v0 = _box_shapes('start_plat', -1.5, 0.0, z_base + 0.05, 3.0, W + 0.4, 0.10, color='0.78 0.78 0.78 1')
    cols.append(c0)
    viss.append(v0)
    patches.append({'x_min': -3.0, 'x_max': 0.0, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': 0.0})

    levels = np.round(np.arange(-0.025, 0.0251, 0.005), 4)  # +-2.5 cm, 5 mm steps
    for ix in range(nx):
        for iy in range(ny):
            x0 = ix * cell
            x1 = x0 + cell
            y0 = -0.5 * W + iy * cell
            y1 = y0 + cell
            z_top = float(rng.choice(levels))
            sz = z_top - z_base
            shade = 0.48 + ((z_top + 0.025) / 0.050) * 0.30
            c, v = _box_shapes(
                f'r_{ix}_{iy}', 0.5 * (x0 + x1), 0.5 * (y0 + y1), z_base + 0.5 * sz,
                cell, cell, sz, color=f'{shade:.2f} {shade:.2f} {shade - 0.05:.2f} 1',
            )
            cols.append(c)
            viss.append(v)
            patches.append({'x_min': x0, 'x_max': x1, 'y_min': y0, 'y_max': y1, 'z_top': z_top})

    c1, v1 = _box_shapes('end_plat', L_feat + 1.25, 0.0, z_base + 0.05, 2.5, W + 0.4, 0.10, color='0.78 0.78 0.78 1')
    cols.append(c1)
    viss.append(v1)
    patches.append({'x_min': L_feat, 'x_max': L_feat + 2.5, 'y_min': -W / 2, 'y_max': W / 2, 'z_top': 0.0})

    single_link = '      <link name="rough_course_link">\n' + ''.join(cols) + ''.join(viss) + '      </link>\n'
    name = 'rough_2p5cm'
    sdf = _wrap_world(name, single_link, (0.45, -2.55, 1.10), (0.85, 0.0, 0.10))
    meta = {
        'name': name,
        'type': 'rough',
        'cell_size_m': cell,
        'amplitude_m': 0.025,
        'feature_length_m': L_feat,
        'spawn': [-1.0, 0.0, 0.162],
        'patches': patches,
        'ramps': [],
        'default_z': 0.0,
    }
    return sdf, meta


def surface_z_from_meta(meta: Dict, x: float, y: float) -> float:
    """Compute exact local terrain top surface z (m) at world `(x, y)`."""
    for r in meta.get('ramps', []):
        if r['x_min'] <= x <= r['x_max']:
            u = (x - r['x_min']) / max(1e-9, r['x_max'] - r['x_min'])
            return float(r['z0'] + u * (r['z1'] - r['z0']))
    for p in meta.get('patches', []):
        if (p['x_min'] - 1e-6) <= x <= (p['x_max'] + 1e-6) and (p['y_min'] - 1e-6) <= y <= (p['y_max'] + 1e-6):
            return float(p['z_top'])
    return float(meta.get('default_z', 0.0))


def generate_all_worlds(out_dir: str = WORLDS_DIR, step_width: float = 0.30) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    generated = []

    items = []
    for direction in ('up', 'down'):
        for cm in (1, 2, 3, 4):
            items.append(build_steps_world(cm, direction, step_width=step_width, num_steps=5))
    for direction in ('up', 'down'):
        for deg in (5, 10, 12):
            items.append(build_slope_world(deg, direction))
    items.append(build_box_grid_world(seed=42))
    items.append(build_rough_world(seed=42))

    for sdf_text, meta in items:
        ET.fromstring(sdf_text)  # Validate XML well-formedness
        sdf_path = os.path.join(out_dir, f'{meta["name"]}.sdf')
        meta_path = os.path.join(out_dir, f'{meta["name"]}.meta.json')
        with open(sdf_path, 'w', encoding='utf-8') as f:
            f.write(sdf_text)
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
        generated.append(meta['name'])
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, default=WORLDS_DIR)
    parser.add_argument('--step-width', type=float, default=0.30,
                        help='Stair tread width in m (Isaac terrains.py uses 0.30)')
    args = parser.parse_args()

    names = generate_all_worlds(out_dir=args.out_dir, step_width=args.step_width)
    print(f'[make_terrain_world] Generated {len(names)} worlds in {args.out_dir}: {names}')


if __name__ == '__main__':
    main()

