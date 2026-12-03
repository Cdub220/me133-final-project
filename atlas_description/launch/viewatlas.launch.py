"""View the Atlas basketball shot in RViz."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    description_dir = Path(__file__).resolve().parents[1]
    urdf_dir = description_dir / 'urdf'
    rviz_config = description_dir / 'rviz/viewatlas.rviz'

    # atlas_shoot.py is the only source of joint states for this model.
    atlas_tf = Node(
        name='atlas_shot_state_publisher',
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': (urdf_dir / 'atlas_v5.urdf').read_text(),
        }],
        remappings=[('joint_states', '/atlas_shot/joint_states')],
    )

    scene_publishers = []
    for model in ('basketball', 'basketball_hoop'):
        scene_publishers.append(Node(
            name=model + '_publisher',
            namespace=model,
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': (urdf_dir / (model + '.urdf')).read_text()}],
        ))

    rviz = Node(
        name='rviz',
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', str(rviz_config)],
        on_exit=Shutdown(),
    )

    return LaunchDescription([atlas_tf, *scene_publishers, rviz])
