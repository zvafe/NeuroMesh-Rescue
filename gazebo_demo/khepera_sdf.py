"""Khepera IV Gazebo Harmonic SDF model & FIMM world generator (3 to 100 robots).

Uses only the minimal Khepera IV meshes pulled from /home/andy/Desktop/K
(stored in gazebo_demo/assets/meshes/) for detailed mode (N <= 16), and switches
automatically to GPU-friendly geometric Khepera IV primitives for large swarms
(up to N = 100) so Gazebo Ogre2 stays silky smooth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from gazebo_demo.fimm_map import FIMMFloorplan, generate_fimm_wall_sdf_snippets

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "meshes"

# Vibrant robot top-hat color palette (RGB in [0, 1])
ROBOT_COLORS: list[tuple[float, float, float]] = [
    (0.05, 0.82, 0.98),  # Cyan
    (0.18, 0.88, 0.45),  # Emerald
    (0.98, 0.58, 0.12),  # Amber
    (0.68, 0.38, 0.98),  # Violet
    (0.98, 0.28, 0.48),  # Coral
    (0.15, 0.92, 0.78),  # Teal
    (0.95, 0.85, 0.18),  # Gold
    (0.32, 0.58, 0.98),  # Cobalt
]


def _khepera_detailed_physics_sdf(
    name: str,
    x: float,
    y: float,
    yaw: float,
    rgb: tuple[float, float, float],
) -> str:
    """Full DiffDrive physics Khepera IV model using OBJ meshes from /home/andy/Desktop/K."""
    r, g, b = rgb
    chassis_uri = f"file://{(ASSETS_DIR / 'khepera4_chassis.obj').resolve()}"
    wheel_uri = f"file://{(ASSETS_DIR / 'khepera4_wheel.obj').resolve()}"
    return f"""    <model name="{name}">
      <pose>{x:.3f} {y:.3f} 0.004 0 0 {yaw:.4f}</pose>
      <link name="base_link">
        <inertial>
          <pose>0 0 0.025 0 0 0</pose>
          <mass>0.460</mass>
          <inertia>
            <ixx>0.000693</ixx><iyy>0.000693</iyy><izz>0.001127</izz>
            <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
          </inertia>
        </inertial>
        <visual name="chassis_mesh">
          <geometry><mesh><uri>{chassis_uri}</uri></mesh></geometry>
        </visual>
        <visual name="top_hat">
          <pose>0 0 0.068 0 0 0</pose>
          <geometry><cylinder><radius>0.032</radius><length>0.024</length></cylinder></geometry>
          <material>
            <ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>
            <diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse>
            <emissive>{r*0.65:.2f} {g*0.65:.2f} {b*0.65:.2f} 1</emissive>
          </material>
        </visual>
        <visual name="heading_arrow">
          <pose>0.045 0 0.056 0 0 0</pose>
          <geometry><box><size>0.045 0.014 0.008</size></box></geometry>
          <material>
            <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>
            <emissive>0.7 0.7 0.7 1</emissive>
          </material>
        </visual>
        <collision name="bumper_col">
          <pose>0 0 0.036 0 0 0</pose>
          <geometry><cylinder><radius>0.070</radius><length>0.044</length></cylinder></geometry>
        </collision>
        <collision name="front_caster">
          <pose>0.0505 0 0.005 0 0 0</pose>
          <geometry><sphere><radius>0.005</radius></sphere></geometry>
          <surface><friction><ode><mu>0.01</mu><mu2>0.01</mu2></ode></friction></surface>
        </collision>
        <collision name="rear_caster">
          <pose>-0.0505 0 0.005 0 0 0</pose>
          <geometry><sphere><radius>0.005</radius></sphere></geometry>
          <surface><friction><ode><mu>0.01</mu><mu2>0.01</mu2></ode></friction></surface>
        </collision>
      </link>
      <link name="left_wheel">
        <pose>0 0.0527 0.021 0 0 0</pose>
        <inertial>
          <mass>0.035</mass>
          <inertia><ixx>0.000004</ixx><iyy>0.000004</iyy><izz>0.000008</izz></inertia>
        </inertial>
        <visual name="wheel_vis">
          <geometry><mesh><uri>{wheel_uri}</uri></mesh></geometry>
        </visual>
        <collision name="wheel_col">
          <pose>0 0 0 1.570796 0 0</pose>
          <geometry><cylinder><radius>0.021</radius><length>0.006</length></cylinder></geometry>
          <surface><friction><ode><mu>1.4</mu><mu2>1.4</mu2></ode></friction></surface>
        </collision>
      </link>
      <joint name="left_wheel_joint" type="revolute">
        <parent>base_link</parent>
        <child>left_wheel</child>
        <axis><xyz>0 1 0</xyz></axis>
      </joint>
      <link name="right_wheel">
        <pose>0 -0.0527 0.021 0 0 0</pose>
        <inertial>
          <mass>0.035</mass>
          <inertia><ixx>0.000004</ixx><iyy>0.000004</iyy><izz>0.000008</izz></inertia>
        </inertial>
        <visual name="wheel_vis">
          <geometry><mesh><uri>{wheel_uri}</uri></mesh></geometry>
        </visual>
        <collision name="wheel_col">
          <pose>0 0 0 1.570796 0 0</pose>
          <geometry><cylinder><radius>0.021</radius><length>0.006</length></cylinder></geometry>
          <surface><friction><ode><mu>1.4</mu><mu2>1.4</mu2></ode></friction></surface>
        </collision>
      </link>
      <joint name="right_wheel_joint" type="revolute">
        <parent>base_link</parent>
        <child>right_wheel</child>
        <axis><xyz>0 1 0</xyz></axis>
      </joint>
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint>
        <right_joint>right_wheel_joint</right_joint>
        <wheel_separation>0.1054</wheel_separation>
        <wheel_radius>0.021</wheel_radius>
        <max_linear_acceleration>3.0</max_linear_acceleration>
        <max_angular_acceleration>8.0</max_angular_acceleration>
        <topic>/{name}/cmd_vel</topic>
        <odom_topic>/{name}/odom</odom_topic>
        <frame_id>{name}/odom</frame_id>
        <child_frame_id>{name}/base_link</child_frame_id>
        <odom_publish_frequency>30</odom_publish_frequency>
      </plugin>
    </model>"""


def _khepera_swarm_kinematic_sdf(
    name: str,
    x: float,
    y: float,
    yaw: float,
    rgb: tuple[float, float, float],
    use_obj_mesh: bool = False,
) -> str:
    """Ultra-fast GPU-friendly Khepera IV model for swarm scale (3 to 100 robots).

    Driven via batched /world/fimm_world/set_pose_vector (1 IPC call for all N robots!).
    """
    r, g, b = rgb
    if use_obj_mesh:
        chassis_uri = f"file://{(ASSETS_DIR / 'khepera4_chassis.obj').resolve()}"
        body_visual = f"""        <visual name="chassis_mesh">
          <geometry><mesh><uri>{chassis_uri}</uri></mesh></geometry>
        </visual>"""
    else:
        body_visual = """        <visual name="lower_bumper">
          <pose>0 0 0.018 0 0 0</pose>
          <geometry><cylinder><radius>0.070</radius><length>0.026</length></cylinder></geometry>
          <material>
            <ambient>0.08 0.30 0.72 1</ambient><diffuse>0.10 0.38 0.85 1</diffuse>
            <specular>0.3 0.3 0.3 1</specular>
          </material>
        </visual>
        <visual name="upper_shell">
          <pose>0 0 0.041 0 0 0</pose>
          <geometry><cylinder><radius>0.064</radius><length>0.022</length></cylinder></geometry>
          <material>
            <ambient>0.85 0.87 0.90 1</ambient><diffuse>0.92 0.94 0.96 1</diffuse>
            <specular>0.2 0.2 0.2 1</specular>
          </material>
        </visual>"""

    return f"""    <model name="{name}">
      <pose>{x:.3f} {y:.3f} 0.005 0 0 {yaw:.4f}</pose>
      <link name="base_link">
        <kinematic>true</kinematic>
        <gravity>false</gravity>
{body_visual}
        <visual name="top_hat">
          <pose>0 0 0.066 0 0 0</pose>
          <geometry><cylinder><radius>0.036</radius><length>0.026</length></cylinder></geometry>
          <material>
            <ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>
            <diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse>
            <emissive>{r*0.70:.2f} {g*0.70:.2f} {b*0.70:.2f} 1</emissive>
          </material>
        </visual>
        <visual name="heading_bar">
          <pose>0.048 0 0.056 0 0 0</pose>
          <geometry><box><size>0.048 0.016 0.008</size></box></geometry>
          <material>
            <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>
            <emissive>0.8 0.8 0.8 1</emissive>
          </material>
        </visual>
      </link>
    </model>"""


def build_fimm_world_sdf(
    fp: FIMMFloorplan,
    robot_spawns: Sequence[tuple[str, float, float, float]],
    mode: str = "swarm",
    detailed_meshes: bool = False,
) -> str:
    """Assemble a complete Gazebo Harmonic SDF world with the 1:10 FIMM building and N Khepera IVs."""
    wall_xml, _ = generate_fimm_wall_sdf_snippets(fp)
    robot_xmls: list[str] = []
    for idx, (name, x, y, yaw) in enumerate(robot_spawns):
        rgb = ROBOT_COLORS[idx % len(ROBOT_COLORS)]
        if mode == "physics":
            robot_xmls.append(_khepera_detailed_physics_sdf(name, x, y, yaw, rgb))
        else:
            robot_xmls.append(
                _khepera_swarm_kinematic_sdf(name, x, y, yaw, rgb, use_obj_mesh=detailed_meshes)
            )

    # Physics step size: 100 Hz (0.01s) in physics mode, 30 Hz (0.033s) in kinematic swarm mode
    step_size = "0.01" if mode == "physics" else "0.0333"
    update_rate = "100" if mode == "physics" else "30"
    robots_block = "\n".join(robot_xmls)

    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="fimm_world">
    <physics name="fimm_physics" type="ignored">
      <max_step_size>{step_size}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>{update_rate}</real_time_update_rate>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>

    <scene>
      <ambient>0.55 0.58 0.64 1</ambient>
      <background>0.07 0.09 0.12 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>

    <gui fullscreen="0">
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui>
          <title>FIMM 1:10 NeuroMesh SNN Swarm</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
        <engine>ogre2</engine>
        <scene>scene</scene>
        <ambient_light>0.55 0.58 0.64</ambient_light>
        <background_color>0.07 0.09 0.12</background_color>
        <camera_pose>12.2 -3.5 23.0 0 1.05 1.5708</camera_pose>
        <camera_clip>
          <near>0.1</near>
          <far>200.0</far>
        </camera_clip>
      </plugin>
      <plugin filename="EntityContextMenuPlugin" name="Entity context menu">
        <gz-gui><property key="state" type="string">floating</property></gz-gui>
      </plugin>
      <plugin filename="GzSceneManager" name="Scene Manager">
        <gz-gui><property key="state" type="string">floating</property></gz-gui>
      </plugin>
      <plugin filename="InteractiveViewControl" name="Interactive view control">
        <gz-gui><property key="state" type="string">floating</property></gz-gui>
      </plugin>
      <plugin filename="MarkerManager" name="Marker manager">
        <gz-gui>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="WorldControl" name="World control">
        <gz-gui>
          <title>World control</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property>
          <property type="double" key="height">60</property>
          <property type="double" key="width">160</property>
          <property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View">
            <line own="left" target="left"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <play_pause>true</play_pause>
        <step>false</step>
        <start_paused>false</start_paused>
      </plugin>
      <plugin filename="WorldStats" name="World stats">
        <gz-gui>
          <title>World stats</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property>
          <property type="double" key="height">70</property>
          <property type="double" key="width">260</property>
          <property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View">
            <line own="right" target="right"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <sim_time>true</sim_time>
        <real_time>true</real_time>
        <real_time_factor>true</real_time_factor>
      </plugin>
    </gui>

    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>12 10 25 0 0 0</pose>
      <diffuse>0.90 0.90 0.92 1</diffuse>
      <specular>0.25 0.25 0.25 1</specular>
      <direction>-0.25 0.15 -1.0</direction>
    </light>

    <!-- Dark architectural ground plane (outside FIMM footprint) -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <pose>12.0 10.0 0 0 0 0</pose>
          <geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry>
          <material>
            <ambient>0.10 0.12 0.15 1</ambient>
            <diffuse>0.12 0.14 0.18 1</diffuse>
            <specular>0.02 0.02 0.02 1</specular>
          </material>
        </visual>
      </link>
    </model>

{wall_xml}

{robots_block}
  </world>
</sdf>
"""
