# minilibero: kiến trúc và so sánh với LIBERO

Các hình dưới đây sinh từ mô phỏng chạy thật bằng `python scripts/make_minilibero_figures.py docs/minilibero` (cần thêm `matplotlib`).

## Luồng tổng quát

![tổng quan](0_overview.png)

Task → Scene XML → Env (MuJoCo) ⇄ Controller ⇄ nguồn action → HDF5. Muốn thêm task mới chỉ cần khai báo trong `minilibero/tasks.py`.

## 1. Task

![task](1_task.png)

Mỗi task khai báo danh sách vật, vùng đặt ngẫu nhiên lúc reset, câu lệnh ngôn ngữ và điều kiện hoàn thành (`on`, `in`). Env kiểm tra điều kiện ở mỗi bước để trả reward 0/1 và done.

## 2. Scene XML

![scene xml](2_scene_xml.png)

`scene.py` sinh file MJCF: bàn, cánh tay 7 khớp ghép từ khối hình học, gripper 2 ngón, 3 camera, đồ vật có `freejoint`. MuJoCo chỉ lo vật lý và render.

## 3. Env

![env](3_env.png)

`reset(seed)` đặt tay về tư thế home và đặt vật ngẫu nhiên. `step(action)` gọi controller, chạy 25 bước vật lý (0.05 s), kiểm tra điều kiện và trả về quan sát.

## 4. Controller

![controller](4_controller.png)

Action 7 số (dx, dy, dz, xoay 3 trục, gripper) ở 20 Hz được đổi thành tư thế đích của đầu tay. IK dùng Jacobian (damped least squares) ra góc khớp đích, sau đó bộ PD ở từng khớp kéo cánh tay tới đó.

## 5. HDF5

![hdf5](5_hdf5.png)

Nguồn action là policy tự động (`collect`) hoặc bàn phím (`teleop`). Mỗi bước ghi ảnh, trạng thái robot, `states` và action theo cấu trúc `data/demo_i/{actions, states, robot_states, rewards, dones, obs/*}` giống LIBERO.

## So với LIBERO

| Khối | LIBERO | minilibero |
|---|---|---|
| Task | File BDDL (`:objects`, `:regions`, `:init`, `:goal`), sinh bằng `task_generation_utils.py` | Khai báo bằng Python trong `tasks.py` |
| Scene | robosuite ghép robot Franka Panda (mesh), asset có sẵn và các scene như `KitchenScene`, `LivingRoomScene` | `scene.py` tự sinh MJCF, robot và vật dựng từ khối hình học |
| Env | `OffScreenRenderEnv` kế thừa `ManipulationEnv` của robosuite, reset theo init state cố định (`.pruned_init`), eval tối đa 600 bước | `MiniLiberoEnv`, reset theo seed, lưu `init_state` trong từng demo |
| Controller | OSC_POSE: tính mô-men xoắn từ mô hình động lực học | Differential IK + PD khớp |
| Thu dữ liệu | Teleop SpaceMouse, `collect_demonstration.py` lưu states/actions thô, `create_dataset.py` replay để render ảnh | `collect` hoặc `teleop` ghi thẳng HDF5 kèm ảnh |

Giống nhau: action 7 số (tối đa 5 cm và 0.5 rad mỗi bước), 20 Hz, ảnh 128×128 agentview và eye_in_hand, cấu trúc HDF5. Khác một chỗ trong dữ liệu: ảnh của minilibero lưu đúng chiều (`macros_image_convention = opencv`), còn ảnh LIBERO bị lộn ngược.
