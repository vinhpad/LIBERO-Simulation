# LIBERO Simulation

Bộ công cụ gọn để chạy mô phỏng [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (robosuite + MuJoCo, robot Franka Panda): tạo môi trường theo suite/task, chạy rollout với policy bất kỳ, đánh giá tỉ lệ thành công, tải và replay demo HDF5, xuất video.

## Yêu cầu

- Python 3.10 hoặc 3.11 (LIBERO chưa hỗ trợ tốt bản mới hơn)
- macOS (Apple Silicon hoặc Intel) hoặc Linux. Không cần GPU NVIDIA.
- Linux không có màn hình: cần `libegl1` (hoặc `libosmesa6` rồi đặt `MUJOCO_GL=osmesa`)

## Cài đặt

```bash
bash scripts/install.sh
source .venv/bin/activate
```

Script sẽ tạo `.venv`, clone LIBERO vào `third_party/LIBERO`, cài thư viện và ghi cấu hình `~/.libero/config.yaml` (bỏ qua câu hỏi tương tác của LIBERO). Dữ liệu demo mặc định nằm ở `./datasets`; đổi bằng `LIBERO_DATASET_DIR=/duong/dan bash scripts/install.sh` hoặc `python -m libero_sim setup --dataset-dir /duong/dan`.

## Cách dùng

Xem danh sách task:

```bash
python -m libero_sim tasks --suite libero_spatial libero_10
```

Chạy thử một task với policy ngẫu nhiên, lưu video vào `videos/`:

```bash
python -m libero_sim rollout --suite libero_spatial --task-id 0 --policy random --episodes 2
```

Xem trực tiếp trong cửa sổ OpenCV (ảnh agentview | wrist), chạy bằng `python` thường, không dùng `mjpython`:

```bash
python -m libero_sim view --suite libero_goal --task-id 3 --episodes 3
```

Trong cửa sổ: SPACE dừng/chạy, N sang episode mới, ESC thoát. Thêm `--policy examples.my_policy:MyPolicy` để xem policy của bạn, `--fast` để chạy nhanh nhất có thể, `--scale 3` để phóng to cửa sổ.

Tải demo (từ HuggingFace `yifengzhu-hf/LIBERO-datasets`), xem nội dung và replay:

```bash
python -m libero_sim download --suite libero_spatial --task-ids 0
python -m libero_sim inspect --suite libero_spatial --task-id 0
python -m libero_sim replay --suite libero_spatial --task-id 0 --demo 0 --mode actions
python -m libero_sim replay --suite libero_spatial --task-id 0 --demo 0 --mode states
```

- `--mode actions`: đặt trạng thái đầu của demo rồi chạy lại chuỗi action, kiểm tra task có hoàn thành không.
- `--mode states`: đặt lại đúng trạng thái MuJoCo ở từng bước, tái hiện chính xác demo.

Bỏ `--task-ids` để tải cả suite. Cả bộ dữ liệu khoảng 100 GB, mỗi file task khoảng 500 đến 750 MB.

Đánh giá theo chuẩn LIBERO (20 init state cố định mỗi task, giới hạn số bước theo suite):

```bash
python -m libero_sim eval --suite libero_spatial --policy examples.my_policy:MyPolicy --episodes 20 --output results/spatial.json
```

## Gắn policy của bạn

Viết một class kế thừa `libero_sim.policies.Policy` với hai hàm `reset(task)` và `act(obs, task)`, trả về action 7 chiều trong khoảng [-1, 1]: 3 chiều dịch vị trí end-effector, 3 chiều xoay, 1 chiều gripper (-1 mở, +1 đóng). Xem mẫu ở `examples/my_policy.py`, rồi truyền vào bằng `--policy module.path:ClassName`.

Lưu ý quan trọng:

- Ảnh từ simulator (và trong file HDF5) bị lộn ngược. Dùng `libero_sim.env.camera_frame(obs, "agentview")` để lấy ảnh đã xoay 180°. Nếu model được train trên ảnh HDF5 thô thì phải xử lý ảnh cùng một kiểu khi chạy.
- Bộ điều khiển là OSC_POSE ở 20 Hz, giống lúc thu demo.
- Sau khi đặt init state, code chạy 10 bước action đứng yên để vật thể ổn định, giống cách các bài báo đánh giá LIBERO.

## Điều khiển bằng OpenVLA, Pi, GR00T

Ba model chạy theo kiểu server và client. Server chạy model (thường trên máy có GPU NVIDIA), còn simulator LIBERO chạy ở máy bạn và gửi ảnh, trạng thái robot, câu lệnh qua mạng để nhận action. Cách này tránh xung đột thư viện giữa ba model và cho phép chạy simulator trên Mac.

Cài phần client (trong `.venv` của repo):

```bash
pip install -r requirements-models.txt
```

| Model | Checkpoint đã fine-tune cho LIBERO | Server | Phần cứng |
|-------|-------------------------------------|--------|-----------|
| OpenVLA 7B | `openvla/openvla-7b-finetuned-libero-{spatial,object,goal,10}` (mỗi suite một checkpoint) | `servers/openvla_server.py` trong repo này | GPU NVIDIA ≥ 16 GB VRAM. Mac Apple Silicon RAM ≥ 32 GB chạy được qua MPS nhưng rất chậm |
| π0 / π0.5 | `gs://openpi-assets/checkpoints/pi05_libero` (một checkpoint cho cả 4 suite), hoặc `pi0_libero` | `scripts/serve_policy.py` của openpi | Bắt buộc GPU NVIDIA (JAX + CUDA), khoảng ≥ 16 GB VRAM |
| GR00T N1.7 | `nvidia/GR00T-N1.7-LIBERO` (thư mục con theo suite) | `gr00t/eval/run_gr00t_server.py` của Isaac-GR00T | Bắt buộc GPU NVIDIA |

Nếu server ở máy khác, mở đường hầm SSH từ máy chạy simulator, ví dụ `ssh -N -L 8000:localhost:8000 user@may-gpu`, rồi giữ `host=localhost`. Hoặc truyền thẳng `--policy-arg host=IP`.

### OpenVLA

Trên máy GPU:

```bash
python -m venv .venv-openvla && source .venv-openvla/bin/activate
pip install -r servers/requirements-openvla.txt
python servers/openvla_server.py --checkpoint openvla/openvla-7b-finetuned-libero-spatial --port 8000
```

Trên máy chạy simulator:

```bash
python -m libero_sim rollout --suite libero_spatial --task-id 0 --policy openvla --policy-arg port=8000
python -m libero_sim eval --suite libero_spatial --policy openvla --episodes 20 --output results/openvla_spatial.json
```

Checkpoint phải khớp suite đang chạy. Client lật ảnh 180°, nén JPEG, resize 224, center crop 0.9 như code eval gốc của OpenVLA, và đổi gripper từ [0, 1] sang -1/+1 của LIBERO.

### Pi (openpi)

Trên máy GPU:

```bash
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git && cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
uv run scripts/serve_policy.py --env LIBERO
```

Lệnh trên dùng π0.5. Muốn dùng π0: `uv run scripts/serve_policy.py policy:checkpoint --policy.config pi0_libero --policy.dir gs://openpi-assets/checkpoints/pi0_libero`.

Trên máy chạy simulator:

```bash
python -m libero_sim rollout --suite libero_10 --task-id 0 --policy pi --policy-arg port=8000
```

Model trả về một chuỗi action, client chạy 5 action rồi mới hỏi lại (đổi bằng `--policy-arg replan=10`).

### GR00T

Trên máy GPU:

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T.git && cd Isaac-GR00T
uv sync --python 3.12
uv run hf download nvidia/GR00T-N1.7-LIBERO --include "libero_spatial/*" --local-dir checkpoints/GR00T-N1.7-LIBERO
uv run python gr00t/eval/run_gr00t_server.py --model-path checkpoints/GR00T-N1.7-LIBERO/libero_spatial --embodiment-tag LIBERO_PANDA --use-sim-policy-wrapper
```

Trên máy chạy simulator:

```bash
python -m libero_sim rollout --suite libero_spatial --task-id 0 --policy groot --policy-arg port=5555
```

Model dự đoán 16 action, client chạy 8 action mỗi lần như cấu hình eval của NVIDIA.

### Ghi chú chung

- Cả ba model được train trên ảnh 256×256, nên khi dùng chúng lệnh `rollout` và `eval` tự đặt độ phân giải 256 nếu không truyền `--resolution`.
- Muốn tự viết model khác theo kiểu chunk action, kế thừa `libero_sim.models.common.ChunkPolicy` và viết hàm `predict(obs, task)`.
- Code client: `libero_sim/models/openvla.py`, `pi.py`, `groot.py`.

## Dùng trong Python

```python
from libero_sim.tasks import get_task, load_init_states
from libero_sim.env import make_env, reset_env, camera_frame, DUMMY_ACTION

task = get_task("libero_object", 2)
env = make_env(task, resolution=128)
obs = reset_env(env, load_init_states(task)[0])
for _ in range(50):
    obs, reward, done, info = env.step(DUMMY_ACTION)
image = camera_frame(obs)
print(task.language, image.shape, env.check_success())
env.close()
```

## Tự tạo dữ liệu giống LIBERO

Quy trình gồm 4 bước, giống cách nhóm LIBERO làm: định nghĩa task, dựng môi trường, điều khiển cánh tay để thu demo, rồi chuyển sang HDF5.

### 1. Định nghĩa task (BDDL)

Viết một file spec YAML mô tả bàn, đồ vật, vùng đặt ban đầu, câu lệnh và điều kiện hoàn thành. Mẫu: `tasks/specs/bowl_on_plate.yaml`.

```bash
python -m libero_sim make-task --spec tasks/specs/bowl_on_plate.yaml
```

Lệnh này dùng `register_task_info` và `generate_bddl_from_task_info` của LIBERO để sinh file BDDL vào `tasks/bddl/`. Tọa độ `center` là (x, y) trên mặt bàn, đơn vị mét: x dương hướng về phía camera agentview, y dương sang trái ảnh. Tên đồ vật lấy trong `third_party/LIBERO/libero/libero/assets` (ví dụ `akita_black_bowl`, `plate`, `ketchup`, `basket`, `wooden_cabinet`).

### 2. Dựng môi trường

```bash
python -m libero_sim show --bddl tasks/bddl/DEMO_KITCHEN_SCENE_put_the_black_bowl_on_the_plate.bddl
```

In vị trí đầu tay và các vật, lưu ảnh scene (agentview | wrist) vào `videos/scene.png`. Thêm `--viewer` để mở cửa sổ xem trực tiếp (chạy bằng `python`, không cần `mjpython`). Mỗi lần reset, vật được đặt ngẫu nhiên trong vùng khai báo, nên các demo sẽ khác nhau.

### 3. Điều khiển cánh tay và thu demo

Cánh tay Franka nhận action 7 số mỗi bước (20 Hz, bộ điều khiển OSC_POSE): `dx, dy, dz` (1.0 tương ứng 5 cm), `droll, dpitch, dyaw` (1.0 tương ứng 0.5 rad), gripper (-1 mở, +1 đóng).

Cách A, teleop bằng bàn phím (chạy bằng `python`, không cần `mjpython`):

```bash
python -m libero_sim teleop --bddl tasks/bddl/DEMO_KITCHEN_SCENE_put_the_black_bowl_on_the_plate.bddl --out data/bowl_raw.hdf5 --num-demos 50
```

| Phím | Tác dụng |
|---|---|
| W / S | đưa tay ra xa / lại gần camera |
| A / D | sang trái / phải ảnh |
| R / F | lên / xuống |
| Z X, T G, C V | xoay quanh 3 trục |
| Space | đóng / mở gripper |
| Q | bỏ demo đang làm |
| Esc | thoát (các demo đã lưu vẫn còn) |

Bấm giữ phím để di chuyển liên tục. Khi task hoàn thành, chương trình chạy thêm 10 bước rồi tự lưu demo và reset cảnh mới. Chạy lại cùng `--out` thì demo được nối thêm vào file cũ.

Cách B, script tự động (pick-and-place theo vị trí vật đọc từ sim, chỉ giữ lần thành công):

```bash
python -m libero_sim collect --bddl tasks/bddl/DEMO_KITCHEN_SCENE_put_the_black_bowl_on_the_plate.bddl --out data/bowl_raw.hdf5 --num-demos 50
```

Script đọc mục tiêu `(On A B)` trong BDDL để biết gắp vật nào, đặt lên đâu (đổi bằng `--source`, `--target`). Điểm gắp được lệch theo loại vật trong `GRASP_OFFSETS` ở `libero_sim/scripted.py` (bát gắp vào vành). `--noise` thêm nhiễu vào điểm gắp để demo đa dạng hơn.

Cách C, dùng policy có sẵn: viết policy như mục "Gắn policy của bạn" rồi truyền vào `collect_scripted` trong `libero_sim/collect.py`.

File thô (`*_raw.hdf5`) giống file `demo.hdf5` của `collect_demonstration.py` trong LIBERO: mỗi demo có `states` (trạng thái MuJoCo trước mỗi action) và `actions`.

### 4. Chuyển sang dataset LIBERO

```bash
python -m libero_sim build --raw data/bowl_raw.hdf5
python -m libero_sim inspect --file data/bowl_demo.hdf5
python -m libero_sim replay --bddl tasks/bddl/DEMO_KITCHEN_SCENE_put_the_black_bowl_on_the_plate.bddl --file data/bowl_demo.hdf5 --demo 0
```

`build` làm giống `scripts/create_dataset.py` của LIBERO: replay action, render camera agentview và eye_in_hand 128x128, bỏ 5 bước đầu, ghi `obs/{agentview_rgb, eye_in_hand_rgb, gripper_states, joint_states, ee_states, ee_pos, ee_ori}`, `actions`, `states`, `robot_states`, `rewards`, `dones` và các attribute `env_name`, `env_args`, `problem_info`, `bddl_file_name`, `bddl_file_content`, `num_demos`, `total`. Demo nào replay không thành công sẽ bị bỏ (giữ lại bằng `--keep-failed`). File ra dùng được ngay với code train của LIBERO hoặc robomimic.

Tham khảo: trên CPU 4 nhân, `collect` mất khoảng 10 giây mỗi demo, `build` khoảng 5 giây mỗi demo.

## Cấu trúc

```
libero_sim/
  paths.py      cấu hình đường dẫn LIBERO
  tasks.py      suite, task, init state, giới hạn bước
  env.py        tạo env, reset, xử lý ảnh
  policies.py   policy zero, random, nạp policy tùy biến
  models/       client cho OpenVLA, Pi, GR00T
  runner.py     chạy episode và đánh giá
  dataset.py    tải và đọc file demo HDF5
  replay.py     replay demo
  viewer.py     xem trực tiếp bằng cửa sổ OpenCV
  taskgen.py    sinh file BDDL từ spec YAML
  custom.py     tạo task từ file BDDL bất kỳ
  teleop.py     điều khiển cánh tay bằng bàn phím
  scripted.py   policy pick-and-place tự động
  collect.py    ghi demo thô và chuyển sang dataset LIBERO
  cli.py        dòng lệnh python -m libero_sim
tasks/specs/    spec YAML của task tự tạo
tasks/bddl/     file BDDL sinh ra
examples/my_policy.py
servers/openvla_server.py
scripts/install.sh
```

## Tốc độ tham khảo

Trên CPU 4 nhân không GPU, ảnh 128×128: khoảng 5 bước mô phỏng mỗi giây, tức một episode libero_spatial (220 bước) mất chừng 45 giây.
