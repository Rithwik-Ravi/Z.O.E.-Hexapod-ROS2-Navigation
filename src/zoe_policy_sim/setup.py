from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'zoe_policy_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/urdf', glob('urdf/*')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
        ('share/' + package_name + '/worlds/terrains', glob('worlds/terrains/*')),
        ('share/' + package_name + '/config', glob('config/*')),
        (os.path.join('share', package_name, 'meshes'), glob('meshes/*.stl')),
        (os.path.join('share', package_name, 'policy', 'stage2_swtest'), glob('policy/stage2_swtest/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Rithwik-Ravi',
    maintainer_email='mailrittyplay@gmail.com',
    description='Isaac Lab RL locomotion policy sim-to-sim package for Z.O.E. 18-DOF hexapod in Gazebo',
    license='BSD-3-Clause',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'zoe_policy_node = zoe_policy_sim.zoe_policy_node:main',
            'zoe_teleop = zoe_policy_sim.zoe_teleop:main',
            'zoe_sim_odom_tf = zoe_policy_sim.sim_odom_tf:main',
            'zoe_cmd_vel_mux = zoe_policy_sim.cmd_vel_mux:main',
            'zoe_scan_tilt_filter = zoe_policy_sim.scan_tilt_filter:main',
        ],
    },
)

