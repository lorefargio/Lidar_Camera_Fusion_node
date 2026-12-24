"""Fusion node, optionally with the LiDAR and camera nodes in the same process (zero-copy).

    ros2 launch lidar_camera_fusion fusion_only.launch.py                       # fusion
    ros2 launch lidar_camera_fusion fusion_only.launch.py with_lidar:=true      # + LiDAR
    ros2 launch lidar_camera_fusion fusion_only.launch.py with_lidar:=true with_camera:=true

fusion_lidar_zero_copy.launch.py and fusion_full_system.launch.py are shortcuts for the last two.
Defaults come from the YAML file of each package; every parameter is also a launch argument.
"""
import os

import yaml
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

# package, parameter file, plugin, node name, argument that enables it
COMPONENTS = [
    ('lidar_perception', 'lidar_perception.yaml', 'lidar_perception::PerceptionNode', 'lidar_perception_node', 'with_lidar'),
    ('camera_perception', 'camera_perception.yaml', 'ZedPerceptionNode', 'zed_perception_node', 'with_camera'),
    ('lidar_camera_fusion', 'fusion.yaml', 'fs_fusion::LidarCameraFusionNode', 'lidar_camera_fusion_node', None),
]


def load_parameters(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)['/**']['ros__parameters']


def package_defaults(package, filename):
    """Parameters of a package, or None if it is not installed."""
    try:
        return load_parameters(os.path.join(get_package_share_directory(package), 'config', filename))
    except (PackageNotFoundError, FileNotFoundError):
        return None


def default_extrinsics_file():
    try:
        return os.path.join(get_package_share_directory('lidar_camera_calibration'), 'config', 'extrinsics.yaml')
    except PackageNotFoundError:
        return ''


def convert(name, text, default):
    if isinstance(default, bool):
        if text.lower() not in ('true', 'false'):
            raise RuntimeError(f"Invalid value for {name}: expected true or false, got '{text}'")
        return text.lower() == 'true'
    try:
        return type(default)(text)
    except ValueError as error:
        raise RuntimeError(f'Invalid value for {name}: {error}') from error


def launch_setup(context):
    def value(name, default=''):
        return convert(name, LaunchConfiguration(name).perform(context), default)

    extrinsics_file = value('extrinsics_file')
    if not extrinsics_file:
        raise RuntimeError('No extrinsics: build lidar_camera_calibration or set extrinsics_file:=<file>')
    loaded = load_parameters(extrinsics_file)
    extrinsics = {name: loaded[name] for name in ('extrinsic_rotation', 'extrinsic_translation')}

    nodes = []
    for package, filename, plugin, node_name, enabled_by in COMPONENTS:
        if enabled_by and not value(enabled_by, False):
            continue
        defaults = package_defaults(package, filename)
        if defaults is None:
            raise RuntimeError(f'Package {package} is not built' + (
                ': it needs CUDA and TensorRT. Without a GPU run pytorch_mask_node.py and leave with_camera:=false'
                if package == 'camera_perception' else ''))
        parameters = {name: value(name, default) for name, default in defaults.items()}
        parameters['use_sim_time'] = value('use_sim_time', False)
        if package != 'camera_perception':
            parameters.update(extrinsics)
        nodes.append(ComposableNode(package=package, plugin=plugin, name=node_name, parameters=[parameters],
                                    extra_arguments=[{'use_intra_process_comms': True}]))

    actions = [ComposableNodeContainer(
        name='fusion_container', namespace='', package='rclcpp_components', executable='component_container_mt',
        composable_node_descriptions=nodes, output='screen')]
    if value('bag'):
        # Gives the nodes the time to start
        actions.append(TimerAction(period=3.0, actions=[
            ExecuteProcess(cmd=['ros2', 'bag', 'play', value('bag')], output='screen')]))
    return actions


def generate_launch_description():
    arguments = {
        'with_lidar': 'false',
        'with_camera': 'false',
        'extrinsics_file': default_extrinsics_file(),
        'bag': '',
        'use_sim_time': 'false',
    }
    for package, filename, _, _, _ in COMPONENTS:
        for name, default in (package_defaults(package, filename) or {}).items():
            arguments.setdefault(name, str(default))
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=default) for name, default in arguments.items()]
        + [OpaqueFunction(function=launch_setup)])
