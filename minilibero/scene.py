import numpy as np

TABLE_TOP = 0.0
TABLE_HALF = (0.45, 0.6)
ROBOT_BASE = (-0.5, 0.0)
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["finger_left", "finger_right"]
FINGER_OPEN = 0.045
EE_SITE = "grip_site"


def look_at(pos, target, up=(0.0, 0.0, 1.0)):
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    forward = target - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    return " ".join(f"{v:.4f}" for v in (*right, *cam_up))


def _fmt(values):
    return " ".join(f"{v:.4f}" for v in values)


ROBOT_XML = """
    <body name="robot_base" pos="{bx} {by} {top}">
      <geom class="robot" type="cylinder" size="0.08 0.05" pos="0 0 0.05" rgba="0.2 0.2 0.22 1"/>
      <body name="link1" pos="0 0 0.1" gravcomp="1">
        <joint name="joint1" axis="0 0 1" range="-2.9 2.9"/>
        <geom class="robot" type="capsule" fromto="0 0 0 0 0 0.22" size="0.06"/>
        <body name="link2" pos="0 0 0.25" gravcomp="1">
          <joint name="joint2" axis="0 1 0" range="-1.9 1.9"/>
          <geom class="robot_dark" type="sphere" size="0.065"/>
          <body name="link3" pos="0 0 0" gravcomp="1">
            <joint name="joint3" axis="0 0 1" range="-2.9 2.9"/>
            <geom class="robot" type="capsule" fromto="0 0 0.06 0 0 0.4" size="0.05"/>
            <body name="link4" pos="0 0 0.4" gravcomp="1">
              <joint name="joint4" axis="0 1 0" range="-2.9 2.9"/>
              <geom class="robot_dark" type="sphere" size="0.055"/>
              <body name="link5" pos="0 0 0" gravcomp="1">
                <joint name="joint5" axis="0 0 1" range="-2.9 2.9"/>
                <geom class="robot" type="capsule" fromto="0 0 0.06 0 0 0.35" size="0.042"/>
                <body name="link6" pos="0 0 0.35" gravcomp="1">
                  <joint name="joint6" axis="0 1 0" range="-2.9 2.9"/>
                  <geom class="robot_dark" type="sphere" size="0.045"/>
                  <body name="link7" pos="0 0 0" gravcomp="1">
                    <joint name="joint7" axis="0 0 1" range="-2.9 2.9"/>
                    <geom class="robot" type="cylinder" fromto="0 0 0.03 0 0 0.07" size="0.035"/>
                    <body name="hand" pos="0 0 0.085" gravcomp="1">
                      <geom class="robot_dark" type="box" size="0.025 0.075 0.015"/>
                      <camera name="eye_in_hand" pos="0.05 0 0.0" xyaxes="0 1 0 1 0 0" fovy="75"/>
                      <site name="grip_site" pos="0 0 0.075" size="0.008" rgba="1 0 0 0.5" group="3"/>
                      <body name="finger_left_body" pos="0 0 0.05" gravcomp="1">
                        <joint name="finger_left" type="slide" axis="0 1 0" range="0 {fo}" damping="5"/>
                        <geom class="finger" type="box" pos="0 0.009 0" size="0.012 0.008 0.04"/>
                      </body>
                      <body name="finger_right_body" pos="0 0 0.05" gravcomp="1">
                        <joint name="finger_right" type="slide" axis="0 -1 0" range="0 {fo}" damping="5"/>
                        <geom class="finger" type="box" pos="0 -0.009 0" size="0.012 0.008 0.04"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
"""

ACTUATOR_XML = """
  <actuator>
    <position name="act1" joint="joint1" kp="2000" kv="150" forcerange="-150 150" forcelimited="true"/>
    <position name="act2" joint="joint2" kp="2000" kv="150" forcerange="-150 150" forcelimited="true"/>
    <position name="act3" joint="joint3" kp="1500" kv="100" forcerange="-100 100" forcelimited="true"/>
    <position name="act4" joint="joint4" kp="1500" kv="100" forcerange="-100 100" forcelimited="true"/>
    <position name="act5" joint="joint5" kp="800" kv="50" forcerange="-50 50" forcelimited="true"/>
    <position name="act6" joint="joint6" kp="800" kv="50" forcerange="-50 50" forcelimited="true"/>
    <position name="act7" joint="joint7" kp="500" kv="30" forcerange="-30 30" forcelimited="true"/>
    <position name="act_finger_left" joint="finger_left" kp="400" ctrlrange="0 {fo}" forcerange="-25 25" forcelimited="true"/>
    <position name="act_finger_right" joint="finger_right" kp="400" ctrlrange="0 {fo}" forcerange="-25 25" forcelimited="true"/>
  </actuator>
"""


def object_xml(obj):
    rgba = _fmt(obj.rgba)
    head = f'    <body name="{obj.name}" pos="0 0 0.5">\n      <freejoint name="{obj.name}_joint"/>\n'
    tail = "    </body>\n"
    if obj.kind == "cube":
        h = obj.size[0]
        geoms = f'      <geom class="object" type="box" size="{h} {h} {h}" mass="{obj.mass}" rgba="{rgba}"/>\n'
    elif obj.kind == "plate":
        r, h = obj.size
        geoms = (
            f'      <geom class="object" type="cylinder" size="{r} {h}" mass="{obj.mass}" rgba="{rgba}"/>\n'
            f'      <geom class="visual" type="cylinder" size="{r * 0.7} {h * 1.05}" rgba="{_fmt([c * 0.85 for c in obj.rgba[:3]] + [1])}"/>\n'
        )
    elif obj.kind == "basket":
        w, hgt, t = obj.size
        parts = [f'      <geom class="object" type="box" size="{w} {w} {t}" pos="0 0 {t}" mass="{obj.mass * 0.4}" rgba="{rgba}"/>\n']
        zc = hgt / 2
        for sx, sy, ex, ey in ((w - t, 0, t, w), (-(w - t), 0, t, w), (0, w - t, w, t), (0, -(w - t), w, t)):
            parts.append(
                f'      <geom class="object" type="box" size="{ex} {ey} {zc}" pos="{sx} {sy} {zc}" mass="{obj.mass * 0.15}" rgba="{rgba}"/>\n'
            )
        geoms = "".join(parts)
    else:
        raise ValueError(f"unknown object kind {obj.kind}")
    return head + geoms + tail


def build_scene_xml(task):
    bx, by = ROBOT_BASE
    agent_pos = (0.85, 0.0, 0.7)
    agent_target = (-0.15, 0.0, 0.05)
    side_pos = (0.1, 0.85, 0.45)
    side_target = (-0.05, 0.0, 0.05)
    objects = "".join(object_xml(o) for o in task.objects)
    return f"""<mujoco model="minilibero_{task.name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="10" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.82 0.9" rgb2="0.95 0.95 0.97" width="256" height="256"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.82 0.82 0.8" rgb2="0.7 0.7 0.68" width="256" height="256"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="8 8"/>
    <texture name="wood_tex" type="2d" builtin="flat" rgb1="0.62 0.47 0.32" width="64" height="64" mark="random" markrgb="0.55 0.4 0.27" random="0.3"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="4 4"/>
  </asset>
  <default>
    <joint damping="2" armature="0.1"/>
    <geom contype="1" conaffinity="3" friction="1 0.005 0.0001" solref="0.004 1"/>
    <default class="robot">
      <geom contype="2" conaffinity="1" rgba="0.92 0.92 0.92 1"/>
    </default>
    <default class="robot_dark">
      <geom contype="2" conaffinity="1" rgba="0.25 0.25 0.28 1"/>
    </default>
    <default class="finger">
      <geom contype="2" conaffinity="1" friction="2 0.01 0.001" rgba="0.15 0.15 0.15 1" condim="4"/>
    </default>
    <default class="object">
      <geom condim="4" friction="1 0.01 0.001"/>
    </default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="1"/>
    </default>
  </default>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    <light pos="1 -1 2" dir="-0.5 0.5 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 -0.75" material="floor_mat"/>
    <body name="table" pos="0 0 {TABLE_TOP}">
      <geom name="table_top" type="box" size="{TABLE_HALF[0]} {TABLE_HALF[1]} 0.025" pos="0 0 -0.025" material="wood_mat"/>
      <geom class="visual" type="box" size="0.03 0.03 0.36" pos="0.4 0.55 -0.41" rgba="0.3 0.25 0.2 1"/>
      <geom class="visual" type="box" size="0.03 0.03 0.36" pos="-0.4 0.55 -0.41" rgba="0.3 0.25 0.2 1"/>
      <geom class="visual" type="box" size="0.03 0.03 0.36" pos="0.4 -0.55 -0.41" rgba="0.3 0.25 0.2 1"/>
      <geom class="visual" type="box" size="0.03 0.03 0.36" pos="-0.4 -0.55 -0.41" rgba="0.3 0.25 0.2 1"/>
    </body>
    <camera name="agentview" pos="{_fmt(agent_pos)}" xyaxes="{look_at(agent_pos, agent_target)}" fovy="50"/>
    <camera name="sideview" pos="{_fmt(side_pos)}" xyaxes="{look_at(side_pos, side_target)}" fovy="55"/>
{ROBOT_XML.format(bx=bx, by=by, top=TABLE_TOP, fo=FINGER_OPEN)}
{objects}  </worldbody>
{ACTUATOR_XML.format(fo=FINGER_OPEN)}
</mujoco>
"""
