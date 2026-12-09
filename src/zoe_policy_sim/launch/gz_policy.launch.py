"""
gz_policy.launch.py — Ignition Gazebo 6 / Gazebo Harmonic launch for Z.O.E. RL policy.

Features:
  - Spawns legs-only 5.0 kg `hexa_rl.urdf` at standing height + 2 cm (`z = 0.162 m`)
  - Loads `ign_ros2_control` (translated to `gz_ros2_control` on Jazzy via `sim_compat`)
  - Bridges `/clock`, `/imu`, `/odom`, `/tf`
  - Spawns `joint_state_broadcaster` + `zoe_position_controller` (or `zoe_pd_controller`)
  - Does NOT launch `hxp_cmd`, `esp_bdg`, or `DiffDrive`
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from rover.sim_compat import is_humble, translate_policy_assets_for_distro


RUNTIME_TMP_DIR = '/tmp/zoe_policy_sim'


def _launch_setup(context, *args, **kwargs):
    pkg_dir = get_package_share_directory('zoe_policy_sim')
    models_share_parent = os.path.dirname(pkg_dir)

    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    headless = LaunchConfiguration('headless').perform(context).lower() == 'true'
    headless_rendering = LaunchConfiguration('headless_rendering').perform(context).lower() == 'true'
    bridge_chase_camera = LaunchConfiguration('bridge_chase_camera').perform(context).lower() == 'true'
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    delay_steps = int(LaunchConfiguration('delay').perform(context))
    sim_flag = LaunchConfiguration('sim').perform(context).lower() == 'true'
    run_policy = LaunchConfiguration('run_policy').perform(context).lower() == 'true'
    control_mode = LaunchConfiguration('control_mode').perform(context).strip().lower()
    spawn_x = LaunchConfiguration('spawn_x').perform(context)
    spawn_y = LaunchConfiguration('spawn_y').perform(context)
    spawn_z = LaunchConfiguration('spawn_z').perform(context)
    spawn_yaw = LaunchConfiguration('spawn_yaw').perform(context)
    stand_ramp_sec = float(LaunchConfiguration('stand_ramp_sec').perform(context))
    world_arg = LaunchConfiguration('world').perform(context).strip()
    urdf_arg = LaunchConfiguration('urdf_path').perform(context).strip()
    controllers_yaml_arg = LaunchConfiguration('controllers_yaml').perform(context).strip()
    runtime_dir = LaunchConfiguration('runtime_dir').perform(context).strip() or RUNTIME_TMP_DIR
    policy_dir_arg = LaunchConfiguration('policy_dir').perform(context).strip()
    obs_noise_scale = float(LaunchConfiguration('obs_noise_scale').perform(context))
    rng_seed = int(LaunchConfiguration('rng_seed').perform(context))
    hw_sensor_mode = LaunchConfiguration('hw_sensor_mode').perform(context).lower() == 'true'
    hw_sensor_cfg_json = LaunchConfiguration('hw_sensor_cfg_json').perform(context).strip()
    single_thread_blas = LaunchConfiguration('single_thread_blas').perform(context).lower() == 'true'

    if control_mode == 'effort':
        controllers_yaml = controllers_yaml_arg or os.path.join(pkg_dir, 'config', 'controllers_effort.yaml')
        controller_name = 'zoe_pd_controller'
        cmd_topic = '/zoe_pd_controller/commands'
    else:
        controllers_yaml = controllers_yaml_arg or os.path.join(pkg_dir, 'config', 'controllers_position.yaml')
        controller_name = 'zoe_position_controller'
        cmd_topic = '/zoe_position_controller/commands'

    urdf_src = urdf_arg if urdf_arg else os.path.join(pkg_dir, 'urdf', 'hexa_rl.urdf')
    world_src = world_arg if world_arg else os.path.join(pkg_dir, 'worlds', 'flat_policy.sdf')

    with open(urdf_src, 'r', encoding='utf-8') as f:
        urdf_text = f.read()
    with open(world_src, 'r', encoding='utf-8') as f:
        world_text = f.read()

    urdf_text = urdf_text.replace('CONTROLLERS_YAML_PLACEHOLDER', controllers_yaml)
    urdf_text, world_text = translate_policy_assets_for_distro(urdf_text, world_text)

    os.makedirs(runtime_dir, exist_ok=True)
    runtime_urdf = os.path.join(runtime_dir, 'hexa_rl_runtime.urdf')
    runtime_world = os.path.join(runtime_dir, 'policy_world_runtime.sdf')
    with open(runtime_urdf, 'w', encoding='utf-8') as f:
        f.write(urdf_text)
    with open(runtime_world, 'w', encoding='utf-8') as f:
        f.write(world_text)

    if gui and not headless:
        gz_args = f'-r {runtime_world}'
    elif headless_rendering:
        gz_args = f'-r -s --headless-rendering {runtime_world}'
    else:
        gz_args = f'-r -s {runtime_world}'

    ns = 'ignition.msgs' if is_humble() else 'gz.msgs'
    bridge_args = [
        f'/clock@rosgraph_msgs/msg/Clock[{ns}.Clock',
        f'/imu@sensor_msgs/msg/Imu[{ns}.IMU',
        f'/odom@nav_msgs/msg/Odometry[{ns}.Odometry',
        f'/tf@tf2_msgs/msg/TFMessage[{ns}.Pose_V',
    ]
    if bridge_chase_camera:
        bridge_args.append(f'/chase_camera/image@sensor_msgs/msg/Image[{ns}.Image')

    blas_env = (
        [
            SetEnvironmentVariable(name='OPENBLAS_NUM_THREADS', value='1'),
            SetEnvironmentVariable(name='OMP_NUM_THREADS', value='1'),
            SetEnvironmentVariable(name='MKL_NUM_THREADS', value='1'),
        ]
        if single_thread_blas
        else [SetEnvironmentVariable(name='ZOE_DISABLE_SINGLE_THREAD_BLAS', value='1')]
    )

    actions = [
        *blas_env,
        SetEnvironmentVariable(
            name='IGN_GAZEBO_RESOURCE_PATH',
            value=f"{models_share_parent}:{os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')}",
        ),
        SetEnvironmentVariable(
            name='GZ_SIM_RESOURCE_PATH',
            value=f"{models_share_parent}:{os.environ.get('GZ_SIM_RESOURCE_PATH', '')}",
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': urdf_text, 'use_sim_time': use_sim_time}],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
            ),
            launch_arguments={'gz_args': gz_args}.items(),
        ),
        Node(
            package='ros_gz_sim',
            executable='create',
            output='screen',
            arguments=[
                '-name', 'hexa_rl',
                '-file', runtime_urdf,
                '-x', spawn_x, '-y', spawn_y, '-z', spawn_z, '-Y', spawn_yaw,
            ],
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=bridge_args,
        ),
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=[
                'joint_state_broadcaster',
                '--controller-manager', '/controller_manager',
                '--controller-manager-timeout', '30',
            ],
            output='screen',
        ),
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=[
                controller_name,
                '--controller-manager', '/controller_manager',
                '--controller-manager-timeout', '30',
            ],
            output='screen',
        ),
    ]

    if run_policy:
        policy_dir = policy_dir_arg if policy_dir_arg else os.path.join(pkg_dir, 'policy', 'stage2_swtest')
        actions.append(
            Node(
                package='zoe_policy_sim',
                executable='zoe_policy_node',
                name='zoe_policy_node',
                output='screen',
                parameters=[{
                    'policy_dir': policy_dir,
                    'sim': sim_flag,
                    'delay_steps': delay_steps,
                    'stand_ramp_sec': stand_ramp_sec,
                    'command_topic': cmd_topic,
                    'obs_noise_scale': obs_noise_scale,
                    'rng_seed': rng_seed,
                    'hw_sensor_mode': hw_sensor_mode,
                    'hw_sensor_cfg_json': hw_sensor_cfg_json,
                    'use_sim_time': use_sim_time,
                }],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('headless_rendering', default_value='false'),
        DeclareLaunchArgument('bridge_chase_camera', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('delay', default_value='0'),
        DeclareLaunchArgument('sim', default_value='true'),
        DeclareLaunchArgument('run_policy', default_value='true'),
        DeclareLaunchArgument('control_mode', default_value='effort'),
        DeclareLaunchArgument('stand_ramp_sec', default_value='3.0'),
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('spawn_y', default_value='0.0'),
        DeclareLaunchArgument('spawn_z', default_value='0.162'),
        DeclareLaunchArgument('spawn_yaw', default_value='0.0'),
        DeclareLaunchArgument('world', default_value=''),
        DeclareLaunchArgument('urdf_path', default_value=''),
        DeclareLaunchArgument('controllers_yaml', default_value=''),
        DeclareLaunchArgument('runtime_dir', default_value=RUNTIME_TMP_DIR),
        DeclareLaunchArgument('policy_dir', default_value=''),
        DeclareLaunchArgument('obs_noise_scale', default_value='0.0'),
        DeclareLaunchArgument('rng_seed', default_value='0'),
        DeclareLaunchArgument('hw_sensor_mode', default_value='false'),
        DeclareLaunchArgument('hw_sensor_cfg_json', default_value=''),
        DeclareLaunchArgument('single_thread_blas', default_value='true'),
        OpaqueFunction(function=_launch_setup),
    ])

