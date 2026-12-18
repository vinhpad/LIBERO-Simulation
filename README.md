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

Xem trực tiếp bằng cửa sổ MuJoCo (trên macOS phải chạy bằng `mjpython`):

```bash
mjpython -m libero_sim view --suite libero_goal --task-id 3
```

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
  viewer.py     xem trực tiếp bằng MuJoCo viewer
  cli.py        dòng lệnh python -m libero_sim
examples/my_policy.py
servers/openvla_server.py
scripts/install.sh
```

## Tốc độ tham khảo

Trên CPU 4 nhân không GPU, ảnh 128×128: khoảng 5 bước mô phỏng mỗi giây, tức một episode libero_spatial (220 bước) mất chừng 45 giây.
