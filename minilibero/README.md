# MiniLibero: mô phỏng kiểu LIBERO tự xây từ đầu

Sơ đồ kiến trúc và so sánh với LIBERO: [docs/minilibero](../docs/minilibero/README.md).

Không dùng LIBERO, robosuite, BDDL hay model robot tải về. Chỉ dùng MuJoCo làm engine vật lý (giống LIBERO, vì robosuite cũng chạy trên MuJoCo), còn lại tự viết: cánh tay robot, bàn, đồ vật, camera, bộ điều khiển, định nghĩa task, điều kiện hoàn thành, policy tự động, teleop bàn phím, ghi dataset HDF5.

## Cài đặt

Chạy được với Python 3.10 trở lên, không cần venv của LIBERO:

```bash
pip install -r requirements-minilibero.txt
python -m minilibero tasks
```

## 1. Dựng môi trường

File `scene.py` sinh ra một file MJCF (XML của MuJoCo) từ code:

- Bàn gỗ, mặt bàn ở z = 0, kích thước 0.9 × 1.2 m.
- Cánh tay 7 khớp đặt ở mép bàn (x = -0.5), dựng từ các khối capsule/cầu: khớp 1 xoay quanh trục đứng, khớp 2 vai, khớp 3 xoay cánh tay, khớp 4 khuỷu, khớp 5 xoay cẳng tay, khớp 6 cổ tay, khớp 7 xoay cổ tay. Cánh tay có `gravcomp` (bù trọng lực) như robot thật.
- Gripper 2 ngón song song, mỗi ngón là một khớp trượt, mở tối đa 9 cm.
- Mỗi khớp có một actuator kiểu `position` (bộ PD), ngón tay có giới hạn lực 25 N để kẹp chặt mà không xuyên vật.
- 3 camera: `agentview` (nhìn từ phía trước bàn, giống LIBERO), `eye_in_hand` (gắn trên bàn tay), `sideview`.
- Đồ vật: khối lập phương, đĩa, giỏ. Mỗi vật có `freejoint` để rơi, va chạm, bị gắp.

Task khai báo trong `tasks.py` (thay cho BDDL): danh sách vật, vùng đặt ngẫu nhiên `(xmin, xmax, ymin, ymax)`, câu lệnh ngôn ngữ, và điều kiện hoàn thành dạng `("on", A, B)` hoặc `("in", A, B)`. Có sẵn 4 task:

```bash
python -m minilibero tasks
python -m minilibero show --task red_cube_on_plate --xml scene.xml
python -m minilibero view --task red_cube_on_plate
```

`show` lưu ảnh 3 camera và (tùy chọn) file MJCF để xem. `view` mở cửa sổ OpenCV hiện 3 camera (phím N đổi cảnh mới, Esc thoát), chạy bằng `python` bình thường trên Mac. Muốn xoay, kéo thả vật bằng chuột thì lưu MJCF bằng `--xml scene.xml` rồi mở bằng `python -m mujoco.viewer --mjcf scene.xml`.

Thêm task mới: thêm một `Task(...)` vào `TASKS` trong `tasks.py`. Thêm loại vật mới: thêm nhánh trong `object_xml` của `scene.py` và cách tính `half_height` trong `ObjectSpec`.

## 2. Điều khiển cánh tay

Action giống LIBERO, 7 số trong [-1, 1], 20 Hz:

| chỉ số | ý nghĩa |
|---|---|
| 0..2 | dịch đầu tay theo x, y, z (1.0 = 5 cm) |
| 3..5 | xoay đầu tay theo trục thế giới (1.0 = 0.5 rad) |
| 6 | gripper: -1 mở, +1 đóng |

Mỗi bước, `controller.py` (Differential IK) làm:

1. Đọc vị trí, hướng hiện tại của đầu tay (`grip_site`), cộng thêm phần dịch/xoay của action ra tư thế đích.
2. Tính Jacobian bằng `mj_jacSite`, giải `dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e` (damped least squares) lặp vài lần, cộng thêm thành phần null-space kéo các khớp về tư thế "home" cho tự nhiên.
3. Gửi góc khớp đích cho actuator `position`, chạy 25 bước vật lý (0.002 s mỗi bước, tổng 0.05 s).

LIBERO dùng OSC (điều khiển lực theo không gian thao tác); ở đây dùng IK + PD khớp vì đơn giản hơn và đủ ổn định. Giao diện action giống nhau nên policy học trên dữ liệu này có cùng dạng đầu ra.

Dùng trong Python:

```python
import numpy as np
from minilibero import MiniLiberoEnv

env = MiniLiberoEnv("red_cube_on_plate", image_size=128)
obs = env.reset(seed=0)
for _ in range(20):
    obs, reward, done, info = env.step(np.array([0.5, 0, -0.3, 0, 0, 0, -1]))
print(env.language, obs["agentview_rgb"].shape, obs["ee_pos"], info["success"])
```

## 3. Thu thập dữ liệu

Cách A, policy tự động (`scripted.py`): đọc vị trí vật từ sim, đi qua các pha: lên trên vật, hạ xuống, đóng gripper, nhấc lên, di chuyển tới đích, hạ xuống, mở, rút lên. Góc xoay cổ tay được căn theo cạnh khối. Có nhiễu nhỏ ở điểm gắp để demo đa dạng. Chỉ giữ lần thành công.

```bash
python -m minilibero collect --task red_cube_on_plate --out data/red_cube_on_plate_demo.hdf5 --num-demos 50 --video videos/collect.mp4
```

Cách B, teleop bàn phím (cửa sổ OpenCV, trên Mac chạy bằng `python` bình thường):

```bash
python -m minilibero teleop --task green_cube_in_basket --out data/green_cube_in_basket_demo.hdf5 --num-demos 20
```

| Phím | Tác dụng |
|---|---|
| W / S | đưa tay ra xa / lại gần camera |
| A / D | sang trái / phải ảnh |
| R / F | lên / xuống |
| Z / X | xoay cổ tay |
| T G, C V | nghiêng tay |
| Space | đóng / mở gripper |
| Q | bỏ demo đang làm |
| Esc | thoát |

Khi task hoàn thành, chương trình chạy thêm 10 bước rồi tự lưu demo và đặt cảnh mới. Ghi tiếp vào cùng file thì demo được nối thêm.

Dataset ghi thẳng theo cấu trúc LIBERO, mỗi task một file:

```
data/
  attrs: env_name, env_args, problem_info, language_instruction, task_name, num_demos, total, tag
  demo_i/
    actions        (T, 7)
    states         (T, 1 + nq + nv)   [time, qpos, qvel] trước mỗi action
    robot_states   (T, 9)             [gripper 2, ee_pos 3, ee_quat 4]
    rewards, dones (T,)
    obs/agentview_rgb, obs/eye_in_hand_rgb   (T, 128, 128, 3) uint8
    obs/joint_states (T, 7), gripper_states (T, 2), ee_pos, ee_ori, ee_quat, ee_states, object_states
    attrs: model_file (MJCF), init_state, num_samples, success
```

Khác LIBERO một chỗ: ảnh lưu đúng chiều (không lộn ngược), attr `macros_image_convention = opencv`.

Kiểm tra và phát lại:

```bash
python -m minilibero inspect --file data/red_cube_on_plate_demo.hdf5
python -m minilibero replay --file data/red_cube_on_plate_demo.hdf5 --demo 0
python -m minilibero replay --file data/red_cube_on_plate_demo.hdf5 --demo 0 --mode states --video videos/replay.mp4
```

`--mode actions` đặt lại trạng thái đầu rồi chạy lại chuỗi action (mô phỏng tất định nên khớp hoàn toàn). `--mode states` đặt lại đúng trạng thái từng bước.

Tốc độ tham khảo trên CPU 4 nhân: khoảng 1500 bước/giây khi không render, khoảng 2 giây mỗi demo ở ảnh 128×128.

## Cấu trúc

```
minilibero/
  scene.py       sinh MJCF: bàn, cánh tay, gripper, camera, đồ vật
  tasks.py       định nghĩa task, vùng đặt vật, điều kiện hoàn thành
  controller.py  Differential IK: action 7 chiều sang góc khớp
  env.py         MiniLiberoEnv: reset, step, quan sát, kiểm tra thành công
  scripted.py    policy gắp đặt tự động
  teleop.py      điều khiển bằng bàn phím
  recorder.py    ghi HDF5 kiểu LIBERO
  collect.py     thu demo tự động
  replay.py      inspect và replay
  video.py       ghép ảnh, lưu video
  cli.py         python -m minilibero
```
