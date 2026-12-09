"""
gz_nav2_legged.launch.py — Full Holonomic Nav2 + SLAM Toolbox + 50 Hz RL Legged Hexapod in Gazebo.

Architecture:
  - Expands `urdf/hexa_rl_nav.urdf.xacro` (5.00 kg legged model + configurable real-mount
    RPLidar A1M8 & RealSense D435 sensors)
  - Spawns in `worlds/sim_world_legged.sdf` (0.5 ms DART, mu=1.0, exact sim_world room + obstacles)
  - Bridges `/clock`, `/imu`, `/odom_gt_3d`, `/scan` (or `/scan_raw`), camera image/info, opt chase cam
  - Launches `zoe_sim_odom_tf` (SIM-ONLY GT `odom -> base_footprint -> base_link` TF & `/odom`)
  - Launches optional `zoe_scan_tilt_filter` (world-Z floor-return filter for tilted scans)
  - Launches `zoe_cmd_vel_mux` (`/cmd_vel_teleop` > `/cmd_vel_nav_smoothed`, 0.5 s timeout -> `/cmd_vel`)
  - Launches `zoe_policy_node` (50 Hz MLP -> 18-DOF PD targets) + `zoe_pd_controller` (1 kHz)
  - Launches `slam_toolbox` (`mapping.launch.py`) + Nav2 (`nav2_legged_overlay.yaml`)
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml
import xacro

from rover.sim_compat import is_humble, prepare_nav2_params, translate_policy_assets_for_distro

RUNTIME_TMP_DIR = '/tmp/zoe_nav2_legged'


def _launch_setup(context, *args, **kwargs):
    pkg_dir = get_package_share_directory('zoe_policy_sim')
    rover_pkg_dir = get_package_share_directory('rover')
    models_share_parent = os.path.dirname(pkg_dir)

    def _cfg(name: str) -> str:
        return LaunchConfiguration(name).perform(context).strip()

    gui = _cfg('gui').lower() == 'true'
    headless = _cfg('headless').lower() == 'true'
    headless_rendering = _cfg('headless_rendering').lower() == 'true'
    bridge_chase_camera = _cfg('bridge_chase_camera').lower() == 'true'
    use_sim_time = _cfg('use_sim_time').lower() == 'true'
    use_slam = _cfg('use_slam').lower() == 'true'
    use_nav2 = _cfg('use_nav2').lower() == 'true'
    open_rviz = _cfg('open_rviz').lower() == 'true'
    run_policy = _cfg('run_policy').lower() == 'true'
    use_scan_tilt_filter = _cfg('use_scan_tilt_filter').lower() == 'true'
    publish_3d_attitude_tf = _cfg('publish_3d_attitude_tf').lower() == 'true'
    single_thread_blas = _cfg('single_thread_blas').lower() == 'true'

    sim_flag = _cfg('sim').lower() == 'true'
    delay_steps = int(_cfg('delay'))
    stand_ramp_sec = float(_cfg('stand_ramp_sec'))
    spawn_x = _cfg('spawn_x')
    spawn_y = _cfg('spawn_y')
    spawn_z = _cfg('spawn_z')
    spawn_yaw = _cfg('spawn_yaw')
    runtime_dir = _cfg('runtime_dir') or RUNTIME_TMP_DIR

    controllers_yaml = os.path.join(pkg_dir, 'config', 'controllers_effort.yaml')
    fastdds_udp_xml = os.path.join(pkg_dir, 'config', 'fastdds_udp_only.xml')
    xacro_path = os.path.join(pkg_dir, 'urdf', 'hexa_rl_nav.urdf.xacro')
    world_src = _cfg('world') or os.path.join(pkg_dir, 'worlds', 'sim_world_legged.sdf')
    params_raw = _cfg('params_file') or os.path.join(pkg_dir, 'config', 'nav2_legged_overlay.yaml')
    slam_params = _cfg('slam_params_file') or os.path.join(rover_pkg_dir, 'config', 'slam_toolbox_params.yaml')
    policy_dir = _cfg('policy_dir') or os.path.join(pkg_dir, 'policy', 'stage2_swtest')

    raw_gz_scan_topic = '/scan_raw' if use_scan_tilt_filter else '/scan'
    mappings = {
        'lidar_x': _cfg('lidar_x'),
        'lidar_y': _cfg('lidar_y'),
        'lidar_z': _cfg('lidar_z'),
        'lidar_roll': _cfg('lidar_roll'),
        'lidar_pitch': _cfg('lidar_pitch'),
        'lidar_yaw': _cfg('lidar_yaw'),
        'camera_x': _cfg('camera_x'),
        'camera_y': _cfg('camera_y'),
        'camera_z': _cfg('camera_z'),
        'camera_roll': _cfg('camera_roll'),
        'camera_pitch': _cfg('camera_pitch'),
        'camera_yaw': _cfg('camera_yaw'),
        'scan_topic': raw_gz_scan_topic,
        'controllers_yaml': controllers_yaml,
    }
    urdf_text = xacro.process_file(xacro_path, mappings=mappings).toxml()
    with open(world_src, 'r', encoding='utf-8') as f:
        world_text = f.read()

    urdf_text, world_text = translate_policy_assets_for_distro(urdf_text, world_text)
    nav2_params_compat = prepare_nav2_params(params_raw)

    os.makedirs(runtime_dir, exist_ok=True)
    runtime_urdf = os.path.join(runtime_dir, 'hexa_rl_nav_runtime.urdf')
    runtime_world = os.path.join(runtime_dir, 'sim_world_legged_runtime.sdf')
    with open(runtime_urdf, 'w', encoding='utf-8') as f:
        f.write(urdf_text)
    with open(runtime_world, 'w', encoding='utf-8') as f:
        f.write(world_text)

    if gui and not headless:
        gz_args = f'-r {runtime_world}'
    elif headless_rendering or headless or not gui:
        # gpu_lidar and camera require ogre2 headless rendering when GUI is off
        gz_args = f'-r -s --headless-rendering {runtime_world}'
    else:
        gz_args = f'-r -s {runtime_world}'

    ns = 'ignition.msgs' if is_humble() else 'gz.msgs'
    bridge_args = [
        f'/clock@rosgraph_msgs/msg/Clock[{ns}.Clock',
        f'/imu@sensor_msgs/msg/Imu[{ns}.IMU',
        f'/odom_gt_3d@nav_msgs/msg/Odometry[{ns}.Odometry',
        f'{raw_gz_scan_topic}@sensor_msgs/msg/LaserScan[{ns}.LaserScan',
        f'/camera/camera/image_raw@sensor_msgs/msg/Image[{ns}.Image',
        f'/camera/camera/camera_info@sensor_msgs/msg/CameraInfo[{ns}.CameraInfo',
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
        SetEnvironmentVariable(
            name='FASTRTPS_DEFAULT_PROFILES_FILE',
            value=fastdds_udp_xml,
        ),
        SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),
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
                'zoe_pd_controller',
                '--controller-manager', '/controller_manager',
                '--controller-manager-timeout', '30',
            ],
            output='screen',
        ),
        Node(
            package='zoe_policy_sim',
            executable='zoe_sim_odom_tf',
            name='zoe_sim_odom_tf',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'publish_3d_attitude_tf': publish_3d_attitude_tf,
                'flat_base_height_m': 0.143,
            }],
        ),
        Node(
            package='zoe_policy_sim',
            executable='zoe_cmd_vel_mux',
            name='zoe_cmd_vel_mux',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'teleop_topic': '/cmd_vel_teleop',
                'nav_topic': '/cmd_vel_nav_smoothed',
                'out_topic': '/cmd_vel',
                'timeout_sec': 0.5,
                'publish_hz': 20.0,
            }],
        ),
    ]

    if use_scan_tilt_filter:
        actions.append(
            Node(
                package='zoe_policy_sim',
                executable='zoe_scan_tilt_filter',
                name='zoe_scan_tilt_filter',
                output='screen',
                parameters=[{
                    'use_sim_time': use_sim_time,
                    'input_scan_topic': '/scan_raw',
                    'output_scan_topic': '/scan',
                    'min_z_m': 0.06,
                    'lidar_x': float(mappings['lidar_x']),
                    'lidar_y': float(mappings['lidar_y']),
                    'lidar_z': float(mappings['lidar_z']),
                    'lidar_roll': float(mappings['lidar_roll']),
                    'lidar_pitch': float(mappings['lidar_pitch']),
                    'lidar_yaw': float(mappings['lidar_yaw']),
                }],
            )
        )

    if run_policy:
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
                    'command_topic': '/zoe_pd_controller/commands',
                    'use_sim_time': use_sim_time,
                }],
            )
        )

    if use_slam:
        actions.append(
            TimerAction(
                period=3.0,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            os.path.join(rover_pkg_dir, 'launch', 'mapping.launch.py')
                        ),
                        launch_arguments={
                            'use_sim_time': 'true' if use_sim_time else 'false',
                            'slam_params_file': slam_params,
                        }.items(),
                    )
                ],
            )
        )

    if use_nav2:
        lifecycle_nodes = [
            'controller_server',
            'smoother_server',
            'planner_server',
            'behavior_server',
            'bt_navigator',
            'waypoint_follower',
            'velocity_smoother',
        ]
        configured_params = ParameterFile(
            RewrittenYaml(
                source_file=nav2_params_compat,
                root_key='',
                param_rewrites={},
                convert_types=True,
            ),
            allow_substs=True,
        )
        actions.append(
            TimerAction(
                period=3.0,
                actions=[
                    GroupAction(actions=[
                        SetParameter('use_sim_time', use_sim_time),
                        Node(
                            package='nav2_controller',
                            executable='controller_server',
                            output='screen',
                            parameters=[configured_params],
                            remappings=[('cmd_vel', 'cmd_vel_nav')],
                        ),
                        Node(
                            package='nav2_smoother',
                            executable='smoother_server',
                            name='smoother_server',
                            output='screen',
                            parameters=[configured_params],
                        ),
                        Node(
                            package='nav2_planner',
                            executable='planner_server',
                            name='planner_server',
                            output='screen',
                            parameters=[configured_params],
                        ),
                        Node(
                            package='nav2_behaviors',
                            executable='behavior_server',
                            name='behavior_server',
                            output='screen',
                            parameters=[configured_params],
                            remappings=[('cmd_vel', 'cmd_vel_nav')],
                        ),
                        Node(
                            package='nav2_bt_navigator',
                            executable='bt_navigator',
                            name='bt_navigator',
                            output='screen',
                            parameters=[configured_params],
                        ),
                        Node(
                            package='nav2_waypoint_follower',
                            executable='waypoint_follower',
                            name='waypoint_follower',
                            output='screen',
                            parameters=[configured_params],
                        ),
                        Node(
                            package='nav2_velocity_smoother',
                            executable='velocity_smoother',
                            name='velocity_smoother',
                            output='screen',
                            parameters=[configured_params],
                            remappings=[
                                ('cmd_vel', 'cmd_vel_nav'),
                                ('cmd_vel_smoothed', '/cmd_vel_nav_smoothed'),
                            ],
                        ),
                    ])
                ],
            )
        )
        actions.append(
            TimerAction(
                period=12.0,
                actions=[
                    Node(
                        package='nav2_lifecycle_manager',
                        executable='lifecycle_manager',
                        name='lifecycle_manager_navigation',
                        output='screen',
                        parameters=[{
                            'autostart': True,
                            'node_names': lifecycle_nodes,
                            'bond_timeout': 20.0,
                            'attempt_respawn_reconnection': True,
                            'use_sim_time': use_sim_time,
                        }],
                    )
                ],
            )
        )

    if open_rviz:
        rviz_cfg = os.path.join(rover_pkg_dir, 'config', 'nav2.rviz')
        actions.append(
            Node(
                package='rviz2',
                executable='rviz2',
                name='rviz2',
                arguments=['-d', rviz_cfg],
                output='screen',
                parameters=[{'use_sim_time': use_sim_time}],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('headless_rendering', default_value='true'),
        DeclareLaunchArgument('bridge_chase_camera', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('use_slam', default_value='true'),
        DeclareLaunchArgument('use_nav2', default_value='true'),
        DeclareLaunchArgument('open_rviz', default_value='true'),
        DeclareLaunchArgument('run_policy', default_value='true'),
        DeclareLaunchArgument('use_scan_tilt_filter', default_value='true'),
        DeclareLaunchArgument('publish_3d_attitude_tf', default_value='true'),
        DeclareLaunchArgument('sim', default_value='true'),
        DeclareLaunchArgument('delay', default_value='0'),
        DeclareLaunchArgument('stand_ramp_sec', default_value='2.0'),
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('spawn_y', default_value='0.0'),
        DeclareLaunchArgument('spawn_z', default_value='0.162'),
        DeclareLaunchArgument('spawn_yaw', default_value='0.0'),
        DeclareLaunchArgument('lidar_x', default_value='0.0'),
        DeclareLaunchArgument('lidar_y', default_value='0.0'),
        DeclareLaunchArgument('lidar_z', default_value='0.25'),
        DeclareLaunchArgument('lidar_roll', default_value='0.0'),
        DeclareLaunchArgument('lidar_pitch', default_value='0.0'),
        DeclareLaunchArgument('lidar_yaw', default_value='0.0'),
        DeclareLaunchArgument('camera_x', default_value='0.110'),
        DeclareLaunchArgument('camera_y', default_value='0.0'),
        DeclareLaunchArgument('camera_z', default_value='0.130'),
        DeclareLaunchArgument('camera_roll', default_value='0.0'),
        DeclareLaunchArgument('camera_pitch', default_value='0.0'),
        DeclareLaunchArgument('camera_yaw', default_value='0.0'),
        DeclareLaunchArgument('world', default_value=''),
        DeclareLaunchArgument('runtime_dir', default_value=RUNTIME_TMP_DIR),
        DeclareLaunchArgument('params_file', default_value=''),
        DeclareLaunchArgument('slam_params_file', default_value=''),
        DeclareLaunchArgument('policy_dir', default_value=''),
        DeclareLaunchArgument('single_thread_blas', default_value='true'),
        OpaqueFunction(function=_launch_setup),
    ])

