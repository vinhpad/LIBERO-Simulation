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
  runner.py     chạy episode và đánh giá
  dataset.py    tải và đọc file demo HDF5
  replay.py     replay demo
  viewer.py     xem trực tiếp bằng MuJoCo viewer
  cli.py        dòng lệnh python -m libero_sim
examples/my_policy.py
scripts/install.sh
```

## Tốc độ tham khảo

Trên CPU 4 nhân không GPU, ảnh 128×128: khoảng 5 bước mô phỏng mỗi giây, tức một episode libero_spatial (220 bước) mất chừng 45 giây.
