import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from minilibero import MiniLiberoEnv
import mujoco
from minilibero.tasks import TASKS
from minilibero.scripted import ScriptedPickPlace
from minilibero.collect import collect_scripted

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/minilibero"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
C = {"task": "#E8A33D", "scene": "#4C8DCB", "env": "#5BAA6A", "ctrl": "#C8574E", "data": "#8A6BBE", "src": "#7A7A7A"}


def box(ax, x, y, w, h, title, body, color, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=color + "22", ec=color, lw=2))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=fs + 3, weight="bold", color=color)
    ax.text(x + 0.015, y + h - 0.1, body, ha="left", va="top", fontsize=fs, family=["JetBrains Mono", "DejaVu Sans Mono"], linespacing=1.35)


def arrow(ax, p, q, text="", color="#333", rad=0.0, fs=9.5, off=(0, 0.02)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=1.8, color=color, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=fs, color=color, style="italic")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name)


env = MiniLiberoEnv("red_cube_on_plate", image_size=320, cameras=("agentview", "eye_in_hand", "sideview"))
obs0 = env.reset(seed=3)

fig = plt.figure(figsize=(17, 8.5))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.97, "minilibero: luồng tổng quát", ha="center", va="top", fontsize=20, weight="bold")
box(ax, 0.02, 0.55, 0.2, 0.33, "1. Task", "tasks.py\n\nobjects + region\nlanguage\ngoal: (on A B)\n      (in A B)\nmax_steps", C["task"])
box(ax, 0.27, 0.55, 0.2, 0.33, "2. Scene XML", "scene.py\n\nbuild_scene_xml(task)\n→ <mujoco> ... \n  bàn, cánh tay 7 khớp\n  gripper, 3 camera\n  vật có freejoint", C["scene"])
box(ax, 0.52, 0.45, 0.22, 0.43, "3. Env", "env.py · MiniLiberoEnv\n\nreset(seed)\n  đặt vật ngẫu nhiên\nstep(action)\n  controller → ctrl\n  25 × mj_step (0.05 s)\n  check_success()\n→ obs, reward, done", C["env"])
box(ax, 0.52, 0.06, 0.22, 0.3, "4. Controller", "controller.py\n\naction 7 số\n→ tư thế đích đầu tay\n→ IK (Jacobian)\n→ góc khớp đích\n→ PD actuator", C["ctrl"])
box(ax, 0.79, 0.55, 0.19, 0.33, "5. HDF5", "recorder.py\n\ndata/demo_i/\n  actions\n  states\n  robot_states\n  rewards, dones\n  obs/*_rgb, ...", C["data"])
box(ax, 0.02, 0.06, 0.45, 0.3, "Nguồn action", "scripted.py   ScriptedPickPlace (tự động gắp-đặt)\nteleop.py     KeyboardTeleop (W/S A/D R/F Z/X Space)\npolicy riêng  act(obs) → 7 số (model đã train)\nreplay.py     đọc actions/states từ HDF5", C["src"])
arrow(ax, (0.22, 0.72), (0.27, 0.72), "spec")
arrow(ax, (0.47, 0.72), (0.52, 0.72), "MjModel")
arrow(ax, (0.74, 0.72), (0.79, 0.72), "mỗi bước")
arrow(ax, (0.6, 0.45), (0.6, 0.36), "", rad=0)
arrow(ax, (0.66, 0.36), (0.66, 0.45), "", rad=0)
ax.text(0.565, 0.405, "action", fontsize=9.5, style="italic", ha="center")
ax.text(0.7, 0.405, "q đích", fontsize=9.5, style="italic", ha="center")
arrow(ax, (0.4, 0.36), (0.52, 0.5), "action", rad=-0.25, off=(-0.06, 0.03))
arrow(ax, (0.52, 0.47), (0.44, 0.36), "obs", rad=0.25, off=(0.03, -0.03))
img = np.concatenate([obs0["agentview_rgb"], obs0["eye_in_hand_rgb"], obs0["sideview_rgb"]], 1)
iax = fig.add_axes([0.765, 0.08, 0.225, 0.3]); iax.imshow(img); iax.axis("off")
iax.set_title("obs: agentview | eye_in_hand | sideview", fontsize=9.5)
save(fig, "0_overview.png")

task = TASKS["red_cube_on_plate"]
fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
ax.add_patch(Rectangle((-0.45, -0.6), 0.9, 1.2, fc="#d9b48f", ec="#8a6a4a"))
ax.add_patch(Circle((-0.5, 0), 0.08, fc="#444", ec="k"))
ax.text(-0.5, -0.13, "robot_base", ha="center", fontsize=9)
cols = {"red_cube": "#d62728", "blue_cube": "#1f4fd1", "plate": "#888888"}
for o in task.objects:
    x0, x1, y0, y1 = o.region
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=cols[o.name], lw=2, ls="--"))
    lx, ly = {"red_cube": (x1 + 0.01, y0 + 0.06), "blue_cube": (x0 - 0.01, y1 + 0.03), "plate": (x1 + 0.01, y1 - 0.01)}[o.name]
    ax.text(lx, ly, f"{o.name} region", color=cols[o.name], fontsize=9, va="top", ha="right" if o.name == "blue_cube" else "left")
e2 = MiniLiberoEnv("red_cube_on_plate", render=False, settle_steps=0)
for s in range(40):
    for name, pose in e2.sample_object_poses().items():
        ax.plot(pose[0], pose[1], "o" if name != "plate" else "s", ms=4 if name != "plate" else 6, color=cols[name], alpha=0.5)
ax.annotate("", xy=(0.3, -0.5), xytext=(0.1, -0.5), arrowprops=dict(arrowstyle="-|>", lw=2))
ax.text(0.2, -0.48, "+x (về phía camera agentview)", ha="center", fontsize=9)
ax.annotate("", xy=(-0.35, -0.3), xytext=(-0.35, -0.5), arrowprops=dict(arrowstyle="-|>", lw=2))
ax.text(-0.33, -0.4, "+y", fontsize=9)
ax.set_xlim(-0.62, 0.5); ax.set_ylim(-0.62, 0.62); ax.set_aspect("equal")
ax.set_title("Nhìn từ trên xuống: vùng đặt vật và 40 lần reset ngẫu nhiên", fontsize=12)
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax = axes[1]; ax.axis("off")
code = '''Task(
  "red_cube_on_plate",
  "put the red cube on the plate",
  [
    cube("red_cube", RED,
         (-0.05, 0.15, -0.25, -0.05)),
    cube("blue_cube", BLUE,
         (-0.10, 0.15, -0.25,  0.25)),
    plate("plate",
         (-0.05, 0.12,  0.08,  0.25)),
  ],
  [("on", "red_cube", "plate")],
)
         region = (xmin, xmax, ymin, ymax)'''
ax.text(0, 1, code, family=["JetBrains Mono", "DejaVu Sans Mono"], fontsize=11, va="top", bbox=dict(fc="#fff7e8", ec=C["task"], lw=2, pad=10))
rule = ('Điều kiện hoàn thành (env.predicate):\n'
        '  on(A, B):  |xy_A − xy_B| < bán kính B\n'
        '             z_A − z_B ≈ cao_A/2 + cao_B/2 (±1.5 cm)\n'
        '  in(A, giỏ): A nằm trong lòng giỏ, thấp hơn miệng\n'
        '  và A gần như đứng yên (vận tốc < 5 cm/s)\n\n'
        'reward = 1 khi mọi goal đúng, done = True\n'
        'Task có sẵn: ' + ", ".join(TASKS))
ax.text(0, 0.38, rule, fontsize=10.5, va="top", wrap=True)
fig.suptitle("Task: thay cho file BDDL của LIBERO", fontsize=17, weight="bold", color=C["task"])
save(fig, "1_task.png")

fig = plt.figure(figsize=(17, 9))
ax = fig.add_axes([0.0, 0.0, 0.42, 0.93]); ax.axis("off")
tree = '''<mujoco>
 <option timestep="0.002"/>
 <worldbody>
  floor (plane)
  table           mặt bàn z = 0
  camera agentview, sideview
  robot_base      x = -0.5
   └ link1   joint1  xoay quanh z
    └ link2   joint2  vai (trục y)
     └ link3   joint3  xoay cánh tay
      └ link4   joint4  khuỷu (trục y)
       └ link5   joint5  xoay cẳng tay
        └ link6   joint6  cổ tay (trục y)
         └ link7   joint7  xoay cổ tay
          └ hand
             camera eye_in_hand
             site grip_site  (đầu tay)
             finger_left   slide 0..4.5 cm
             finger_right  slide 0..4.5 cm
  red_cube   <freejoint/> box 4.4 cm
  blue_cube  <freejoint/>
  plate      <freejoint/> cylinder r 8 cm
 </worldbody>
 <actuator>
  position act1..act7    (PD, kp 500..2000)
  position act_finger_*  (lực ≤ 25 N)
 </actuator>
</mujoco>'''
ax.text(0.02, 0.98, tree, family=["JetBrains Mono", "DejaVu Sans Mono"], fontsize=10.5, va="top", bbox=dict(fc="#eef4fb", ec=C["scene"], lw=2, pad=10))
side = env.render("sideview")
r2 = mujoco.Renderer(env.model, 480, 640)
cam = mujoco.MjvCamera(); cam.lookat[:] = (-0.2, 0, 0.25); cam.distance = 1.6; cam.azimuth = 120; cam.elevation = -20
opt = mujoco.MjvOption(); opt.frame = mujoco.mjtFrame.mjFRAME_SITE; opt.sitegroup[3] = 1
r2.update_scene(env.data, camera=cam, scene_option=opt)
big = r2.render()
iax = fig.add_axes([0.44, 0.33, 0.55, 0.6]); iax.imshow(big); iax.axis("off")
iax.set_title("Scene dựng từ XML (khung toạ độ = grip_site)", fontsize=11)
for i, (k, t) in enumerate([("agentview_rgb", "agentview"), ("eye_in_hand_rgb", "eye_in_hand"), ("sideview_rgb", "sideview")]):
    a = fig.add_axes([0.44 + i * 0.185, 0.02, 0.175, 0.28]); a.imshow(obs0[k]); a.axis("off"); a.set_title(t, fontsize=10)
fig.suptitle("Scene XML: scene.py sinh file MJCF, MuJoCo dựng mô hình vật lý", fontsize=17, weight="bold", color=C["scene"])
save(fig, "2_scene_xml.png")

env.reset(seed=3)
pol = ScriptedPickPlace(env, rng=np.random.default_rng(3))
o = env.reset(seed=3); pol.reset()
snaps, rec = {}, {"t": [], "ee": [], "q": [], "g": [], "a": [], "r": []}
for t in range(200):
    a = pol.act(o)
    rec["t"].append(t); rec["ee"].append(o["ee_pos"]); rec["q"].append(o["joint_states"]); rec["g"].append(o["gripper_states"][0]); rec["a"].append(a)
    if t in (0, 15, 30, 45):
        snaps[t] = o["agentview_rgb"]
    o, r, d, info = env.step(a); rec["r"].append(r)
    if d:
        snaps[t + 1] = o["agentview_rgb"]; break
for k in rec: rec[k] = np.array(rec[k])

fig = plt.figure(figsize=(17, 9))
ax = fig.add_axes([0, 0.42, 1, 0.53]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.01, 0.35, 0.17, 0.55, "reset(seed)", "mj_resetData\nq tay = home\nngón mở\nđặt vật ngẫu nhiên\nchạy 10 bước\ncho vật ổn định", C["env"])
box(ax, 0.24, 0.35, 0.17, 0.55, "policy", "act(obs)\n→ action 7 số\n[dx dy dz\n rx ry rz\n gripper]", C["src"])
box(ax, 0.47, 0.35, 0.25, 0.55, "step(action)", "1. clip [-1, 1]\n2. controller → q đích\n3. ctrl ← q đích, ngón\n4. mj_step × 25\n   (0.002 s × 25 = 0.05 s)\n5. check_success()\n6. observe()", C["env"])
box(ax, 0.78, 0.35, 0.21, 0.55, "trả về", "obs: dict\n  agentview_rgb\n  eye_in_hand_rgb\n  joint_states (7)\n  gripper_states (2)\n  ee_pos/ee_ori/ee_quat\n  object_states\nreward, done, info", C["env"])
arrow(ax, (0.18, 0.62), (0.24, 0.62), "obs")
arrow(ax, (0.41, 0.62), (0.47, 0.62), "action")
arrow(ax, (0.72, 0.62), (0.78, 0.62), "")
arrow(ax, (0.88, 0.35), (0.33, 0.35), "lặp lại 20 lần mỗi giây đến khi done", rad=-0.3, off=(0, -0.2))
ks = sorted(snaps)
for i, k in enumerate(ks):
    a = fig.add_axes([0.01 + i * 0.2, 0.04, 0.18, 0.33]); a.imshow(snaps[k]); a.axis("off")
    a.set_title(f"bước {k}" + ("  reward = 1, done" if i == len(ks) - 1 else ""), fontsize=10)
fig.suptitle("Env: vòng reset / step (ảnh thật từ một episode)", fontsize=17, weight="bold", color=C["env"])
save(fig, "3_env.png")

c2 = MiniLiberoEnv("red_cube_on_plate", render=False)
c2.reset(seed=0)
seq = [([1, 0, 0], 10), ([0, 0, 0], 6), ([0, 0, -1], 8), ([0, 0, 0], 6)]
tgt, act_, t_, qs = [], [], [], []
p0 = c2.ee_pose()[0]
for v, n in seq:
    for _ in range(n):
        a = np.array(v + [0, 0, 0, -1.0]); tp, _ = c2.controller.target_from_action(c2.data, a)
        tgt.append(tp); c2.step(a); act_.append(c2.ee_pose()[0]); qs.append(c2.data.qpos[c2.controller.qpos_idx].copy())
tgt, act_ = np.array(tgt), np.array(act_)
fig = plt.figure(figsize=(17, 9.5))
ax = fig.add_axes([0, 0.5, 1, 0.45]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
steps = [("action", "[dx dy dz rx ry rz g]\n∈ [-1, 1]"), ("tư thế đích", "p* = p + 0.05·d\nR* = exp(0.5·r)·R"),
         ("sai số", "e = [p* − p,\n     rotvec(R* Rᵀ)]"), ("IK (DLS)", "dq = Jᵀ(JJᵀ+λ²I)⁻¹ e\n+ null-space về home\nlặp 8 lần"),
         ("q đích", "ctrl[act1..7] = q\nngón: 0 nếu g>0\n      4.5 cm nếu g≤0"), ("PD + vật lý", "τ = kp(q*−q) − kv·q̇\n25 × mj_step")]
w = 0.145
for i, (t, b) in enumerate(steps):
    x = 0.01 + i * (w + 0.02)
    box(ax, x, 0.42, w, 0.45, t, b, C["ctrl"], fs=9.5)
    if i:
        arrow(ax, (x - 0.02, 0.64), (x, 0.64))
ax.text(0.5, 0.25, "J lấy từ mj_jacSite(grip_site); p, R = vị trí và hướng hiện tại của grip_site. Mỗi bước 0.05 s, tối đa 5 cm và 0.5 rad.", ha="center", fontsize=11)
names = "xyz"
qs = np.array(qs)
for i in (0, 2):
    a = fig.add_axes([0.05 + (i // 2) * 0.32, 0.07, 0.27, 0.33])
    a.plot((tgt[:, i] - p0[i]) * 100, "--", color="#999", label="đích p*")
    a.plot((act_[:, i] - p0[i]) * 100, color=C["ctrl"], lw=2, label="thực tế")
    a.set_title(f"trục {names[i]}", fontsize=11); a.set_xlabel("bước"); a.set_ylabel("cm"); a.grid(alpha=0.3)
    if i == 0: a.legend(fontsize=9)
a = fig.add_axes([0.69, 0.07, 0.27, 0.33])
for j in range(7):
    a.plot(qs[:, j], label=f"joint{j + 1}")
a.set_title("góc khớp thực tế (rad)", fontsize=11); a.set_xlabel("bước"); a.grid(alpha=0.3); a.legend(fontsize=8, ncol=2)
fig.text(0.5, 0.45, "Thử thật: dx = 1 trong 10 bước, đứng yên, rồi dz = −1 trong 8 bước", ha="center", fontsize=12)
fig.suptitle("Controller: Differential IK + PD khớp", fontsize=17, weight="bold", color=C["ctrl"])
save(fig, "4_controller.png")

path = os.path.join(tempfile.mkdtemp(), "demo.hdf5")
if os.path.exists(path): os.remove(path)
collect_scripted("red_cube_on_plate", path, num_demos=2, image_size=128, seed=3)
with h5py.File(path) as f:
    d = f["data/demo_0"]
    lines = ["demo.hdf5", " └ data/", "    attrs: env_name, env_args, problem_info,", "           language_instruction, num_demos, total"]
    lines.append(" └ demo_0/")
    def walk(name, obj):
        if hasattr(obj, "shape"):
            lines.append(f"      {name:22s} {str(obj.shape):18s} {obj.dtype}")
    d.visititems(walk)
    lines += ["      attrs: model_file (XML), init_state,", "             num_samples, success", " └ demo_1/ ..."]
    frames = d["obs/agentview_rgb"][()]; wrist = d["obs/eye_in_hand_rgb"][()]
    acts = d["actions"][()]; rew = d["rewards"][()]; ee = d["obs/ee_pos"][()]
fig = plt.figure(figsize=(18, 10))
ax = fig.add_axes([0, 0.0, 0.38, 0.93]); ax.axis("off")
ax.text(0.02, 0.98, "\n".join(lines), family=["JetBrains Mono", "DejaVu Sans Mono"], fontsize=10, va="top", bbox=dict(fc="#f3effa", ec=C["data"], lw=2, pad=10))
T = len(acts); idx = np.linspace(0, T - 1, 6).astype(int)
for i, k in enumerate(idx):
    a = fig.add_axes([0.4 + i * 0.098, 0.74, 0.093, 0.17]); a.imshow(frames[k]); a.axis("off"); a.set_title(f"t={k}", fontsize=9)
    a = fig.add_axes([0.4 + i * 0.098, 0.56, 0.093, 0.17]); a.imshow(wrist[k]); a.axis("off")
fig.text(0.39, 0.82, "agentview_rgb", rotation=90, va="center", fontsize=9)
fig.text(0.39, 0.645, "eye_in_hand_rgb", rotation=90, va="center", fontsize=9)
a = fig.add_axes([0.43, 0.3, 0.55, 0.2])
for i, (n, c) in enumerate(zip(["dx", "dy", "dz"], ["#d62728", "#2ca02c", "#1f77b4"])):
    a.plot(acts[:, i], color=c, label=n)
a.plot(acts[:, 6], color="k", lw=2, label="gripper"); a.legend(ncol=4, fontsize=9, loc="lower left"); a.set_title("actions[:, 0:3] và actions[:, 6]", fontsize=10); a.grid(alpha=0.3)
a = fig.add_axes([0.43, 0.05, 0.55, 0.18])
for i, (n, c) in enumerate(zip(["x", "y", "z"], ["#d62728", "#2ca02c", "#1f77b4"])):
    a.plot(ee[:, i], color=c, label=f"ee_pos {n}")
a2 = a.twinx(); a2.step(range(T), rew, color=C["data"], lw=2, where="post"); a2.set_ylabel("rewards", color=C["data"]); a2.set_ylim(-0.1, 1.5)
a.legend(ncol=3, fontsize=9, loc="upper left"); a.set_xlabel("bước"); a.grid(alpha=0.3); a.set_title("obs/ee_pos và rewards", fontsize=10)
fig.suptitle(f"HDF5: một demo thật ({T} bước, \"put the red cube on the plate\")", fontsize=17, weight="bold", color=C["data"])
save(fig, "5_hdf5.png")
