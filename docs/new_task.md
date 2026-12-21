# Tạo một task mới trong LIBERO

Tài liệu này gom mọi thứ cần biết để tạo một task mới chạy được trong LIBERO: viết file BDDL, chọn bàn và đồ vật, khai báo vùng, viết điều kiện hoàn thành, sinh init states, thu demo, tạo dataset HDF5, đánh giá policy và đăng ký task vào một suite. Mọi chi tiết đều được đối chiếu với mã nguồn [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (thư mục `libero/libero/`) và đã chạy thử trên repo này.

Muốn làm ngay thì đọc mục 1 và mục 12 (ví dụ đầu cuối). Các mục còn lại là tra cứu.

## Mục lục

1. [Một task gồm những gì](#1-một-task-gồm-những-gì)
2. [Cú pháp BDDL](#2-cú-pháp-bddl)
3. [Bàn làm việc và problem class](#3-bàn-làm-việc-và-problem-class)
4. [Danh sách đồ vật](#4-danh-sách-đồ-vật)
5. [Vùng (region)](#5-vùng-region)
6. [Predicate: điều kiện ban đầu và mục tiêu](#6-predicate-điều-kiện-ban-đầu-và-mục-tiêu)
7. [Ba cách sinh file BDDL](#7-ba-cách-sinh-file-bddl)
8. [Init states](#8-init-states)
9. [Thu demo](#9-thu-demo)
10. [Tạo dataset HDF5](#10-tạo-dataset-hdf5)
11. [Đánh giá policy và đăng ký vào suite](#11-đánh-giá-policy-và-đăng-ký-vào-suite)
12. [Ví dụ đầu cuối](#12-ví-dụ-đầu-cuối)
13. [Mở rộng: đồ vật, predicate, scene mới](#13-mở-rộng-đồ-vật-predicate-scene-mới)
14. [Lỗi hay gặp](#14-lỗi-hay-gặp)

## 1. Một task gồm những gì

| Thành phần | Là gì | Ai tạo ra |
|---|---|---|
| File `.bddl` | Mô tả bàn, đồ vật, vùng, trạng thái ban đầu, mục tiêu và câu lệnh | Bạn viết, hoặc sinh bằng `make-task` |
| Problem class | Class Python dựng scene MuJoCo từ BDDL (bàn, tường, sàn, camera, robot) | Có sẵn 6 class trong LIBERO, chọn theo tên bàn |
| Đồ vật (asset) | Mesh + MJCF của từng loại vật | Có sẵn 49 loại trong `libero/libero/assets` |
| File `.pruned_init` | 50 trạng thái MuJoCo cố định để reset khi eval | `make-init` |
| Demo thô | `states` + `actions` của từng lần làm mẫu | `teleop`, `collect` hoặc `collect_demonstration.py` |
| Dataset `*_demo.hdf5` | Demo có ảnh, proprio, reward, done theo định dạng robomimic | `build` hoặc `create_dataset.py` |
| Đăng ký suite | Để `benchmark.get_benchmark_dict()` và code train của LIBERO thấy task | Sửa `libero_suite_task_map.py` hoặc tự đăng ký class (mục 11) |

Luồng chạy khi tạo env:

```
file .bddl
  └─ robosuite_parse_problem()          đọc objects, regions, init, goal, language
       └─ TASK_MAPPING[problem_name]     chọn problem class, ví dụ Libero_Kitchen_Tabletop_Manipulation
            ├─ dựng arena (bàn, tường, sàn) + robot MountedPanda + camera
            ├─ OBJECTS_DICT[category]    nạp mesh từng đồ vật
            ├─ placement sampler         đặt vật ngẫu nhiên trong vùng theo :init
            └─ _check_success()          AND tất cả predicate trong :goal sau mỗi step
```

Các lệnh của repo này cho cả quy trình:

```bash
python -m libero_sim make-task --spec tasks/specs/<task>.yaml
python -m libero_sim show      --bddl tasks/bddl/<TASK>.bddl
python -m libero_sim make-init --bddl tasks/bddl/<TASK>.bddl
python -m libero_sim teleop    --bddl tasks/bddl/<TASK>.bddl --out data/<task>_raw.hdf5
python -m libero_sim collect   --bddl tasks/bddl/<TASK>.bddl --out data/<task>_raw.hdf5
python -m libero_sim build     --raw data/<task>_raw.hdf5
python -m libero_sim eval      --bddl tasks/bddl/<TASK>.bddl --policy <policy>
```

## 2. Cú pháp BDDL

BDDL (BEHAVIOR Domain Definition Language) là biến thể của PDDL. Một file có các khối sau, theo đúng thứ tự này:

```lisp
(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language put the cream cheese on the plate)
    (:regions
      (plate_init_region
          (:target kitchen_table)
          (:ranges (
              (-0.02 0.16 0.02 0.2)
            )
          )
          (:yaw_rotation (
              (0.0 0.0)
            )
          )
      )
      (top_region
          (:target wooden_cabinet_1)
      )
    )

  (:fixtures
    kitchen_table - kitchen_table
    wooden_cabinet_1 - wooden_cabinet
  )

  (:objects
    cream_cheese_1 - cream_cheese
    plate_1 - plate
  )

  (:obj_of_interest
    cream_cheese_1
    plate_1
  )

  (:init
    (On wooden_cabinet_1 kitchen_table_wooden_cabinet_init_region)
    (On cream_cheese_1 kitchen_table_cream_cheese_init_region)
    (On plate_1 kitchen_table_plate_init_region)
  )

  (:goal
    (And (On cream_cheese_1 plate_1))
  )
)
```

| Khối | Ý nghĩa |
|---|---|
| `(problem X)` | Tên problem class. Phải trùng (không phân biệt hoa thường) với một class đã `@register_problem`, xem mục 3. |
| `:domain` | Luôn là `robosuite`. |
| `:language` | Câu lệnh ngôn ngữ, chính là `language_instruction` mà policy nhận. |
| `:regions` | Các vùng có tên. Vùng trên bàn có `:target <tên bàn>` và `:ranges ((x_min y_min x_max y_max))`. Vùng gắn với một vật (ngăn kéo, mặt tủ, lòng giỏ) chỉ có `:target <tên vật>`, tọa độ lấy từ site trong MJCF của vật. `:yaw_rotation ((min max))` là góc xoay quanh trục z, đơn vị radian, chỉ dùng cho fixture. |
| `:fixtures` | Vật cố định không có khớp tự do: bàn, tủ, bếp, giá. Dạng `tên_thể_hiện - loại`. |
| `:objects` | Vật di chuyển được (có free joint). Tên thể hiện là `<loại>_<số>`, ví dụ `akita_black_bowl_1 akita_black_bowl_2 - akita_black_bowl`. |
| `:obj_of_interest` | Các vật liên quan tới task. Chỉ dùng làm thông tin (có trong `problem_info`), không ảnh hưởng tới mô phỏng. |
| `:init` | Mỗi dòng đặt một vật: `(On vật vùng)`, `(On vật vật_khác)`, `(In vật vùng_của_vật_khác)`, `(Open ...)`, `(Close ...)`, `(Turnon ...)`, `(Turnoff ...)`. |
| `:goal` | Luôn bọc trong `(And ...)`. Task thành công khi mọi predicate đều đúng cùng lúc. Không có `Or` hay `Not`. |

Quy ước tên vùng khi dùng: vùng tên `plate_init_region` khai báo trên `kitchen_table` được gọi trong `:init`/`:goal` là `kitchen_table_plate_init_region`. Vùng `top_region` của `wooden_cabinet_1` được gọi là `wooden_cabinet_1_top_region`. Nói chung: `<target>_<tên vùng>`.

Tên file BDDL do LIBERO sinh có dạng `<TÊN_SCENE_IN_HOA>_<câu lệnh nối bằng _>.bddl`, ví dụ `KITCHEN_SCENE3_turn_on_the_stove.bddl`. Benchmark của LIBERO suy ra câu lệnh từ tên file (`grab_language_from_filename`), nên đổi tên file sẽ đổi câu lệnh hiển thị trong suite.

## 3. Bàn làm việc và problem class

Mỗi problem class gắn với một loại bàn (workspace). Bộ sinh BDDL chọn class theo `workspace_name` của scene:

| `workspace` | Problem class trong BDDL | Robot | Cảnh |
|---|---|---|---|
| `main_table` | `LIBERO_Tabletop_Manipulation` | MountedPanda | Bàn đơn giản (libero_spatial, libero_object) |
| `kitchen_table` | `LIBERO_Kitchen_Tabletop_Manipulation` | MountedPanda | Bếp |
| `living_room_table` | `LIBERO_Living_Room_Tabletop_Manipulation` | MountedPanda | Phòng khách |
| `study_table` | `LIBERO_Study_Tabletop_Manipulation` | MountedPanda | Phòng làm việc |
| `coffee_table` | `LIBERO_Coffee_Table_Manipulation` | OnTheGroundPanda | Bàn trà thấp |
| `floor` | `LIBERO_Floor_Manipulation` | OnTheGroundPanda | Đồ đặt trên sàn (libero_object) |

Mã nguồn: `libero/libero/envs/problems/*.py`, `get_suite_generator_func` trong `libero/libero/utils/task_generation_utils.py`.

Bàn phải nằm trong `:fixtures` với số lượng 1 và tên thể hiện trùng tên loại (`kitchen_table - kitchen_table`, `main_table - table`). Mặt bàn bếp cao khoảng z = 0.90 m trong hệ tọa độ thế giới.

Điều khiển giống nhau ở mọi class: robot Panda, controller `OSC_POSE`, 20 Hz, action 7 số `[dx, dy, dz, droll, dpitch, dyaw, gripper]` trong [-1, 1]. Một đơn vị ứng với 5 cm và 0.5 rad, gripper -1 là mở, +1 là đóng. Camera mặc định: `agentview` và `robot0_eye_in_hand`.

## 4. Danh sách đồ vật

Tên loại dùng trong `:objects`/`:fixtures` lấy từ `OBJECTS_DICT` (`libero/libero/envs/objects/`). Danh sách dưới đây in ra từ chính bản LIBERO đã cài.

| Nhóm | Loại |
|---|---|
| HOPE (hộp, chai nhỏ) | `alphabet_soup` `bbq_sauce` `butter` `cherries` `chocolate_pudding` `cookies` `corn` `cream_cheese` `ketchup` `macaroni_and_cheese` `mayo` `milk` `new_salad_dressing` `orange_juice` `popcorn` `salad_dressing` `tomato_sauce` |
| Google Scanned | `akita_black_bowl` `basket` `chefmate_8_frypan` `glazed_rim_porcelain_ramekin` `plate` `rack` `white_bowl` |
| Có khớp (articulated) | `basin_faucet` `faucet` `flat_stove` `microwave` `short_cabinet` `short_fridge` `slide_cabinet` `white_cabinet` `window` `wooden_cabinet` |
| TurboSquid | `black_book` `bowl_drainer` `desk_caddy` `dining_set_group` `moka_pot` `porcelain_mug` `red_coffee_mug` `white_storage_box` `white_yellow_mug` `wine_bottle` `wine_rack` `wooden_shelf` `wooden_tray` `wooden_two_layer_shelf` `yellow_book` |

In lại danh sách trên máy của bạn:

```bash
python -c "from libero.libero.envs.objects import OBJECTS_DICT; print(sorted(OBJECTS_DICT))"
```

Vật có khớp và đồ lớn (tủ, bếp, giá, lò vi sóng) thường đặt trong `:fixtures`. Giỏ (`basket`), khay, đĩa, bát đặt trong `:objects`.

Vùng có sẵn trên từng vật (affordance region), dùng làm đích cho `In`/`On`/`Open`:

| Loại | Vùng |
|---|---|
| `basket`, `wooden_tray` | `contain_region` |
| `wooden_cabinet`, `white_cabinet`, `wooden_shelf` | `top_side` `top_region` `middle_region` `bottom_region` |
| `short_cabinet` | `top_region` `middle_region` `bottom_region` |
| `short_fridge` | `upper_region` `middle_region` `lower_region` |
| `wooden_two_layer_shelf` | `top_side` `top_region` `bottom_region` |
| `microwave` | `top_side` `heating_region` |
| `flat_stove` | `cook_region` |
| `wine_rack` | `top_region` |
| `bowl_drainer` | `left_region` `right_region` |
| `desk_caddy` | `front_contain_region` `back_contain_region` `left_contain_region` `right_contain_region` |
| `white_storage_box` | `top_side` `bottom_side` `left_side` `right_side` |
| `dining_set_group` | `center_region` |
| `faucet` | `handleStartOpen` `handleStartClose` |
| `basin_faucet` | `hot_water` `cold_water` |
| `window` | `handleOpenStart` `handleCloseStart` |

Ở cabinet, `*_region` là lòng ngăn kéo (dùng với `In`, `Open`, `Close`), còn `top_side` là mặt trên của tủ (dùng với `On`).

## 5. Vùng (region)

Tọa độ `:ranges` là `(x_min y_min x_max y_max)` tính bằng mét, so với tâm mặt bàn. Với camera agentview:

- x dương: ra xa robot, về phía camera (xuống dưới trong ảnh agentview).
- y dương: sang trái ảnh.
- Robot đứng ở khoảng x = -0.66, đầu tay lúc reset ở khoảng (-0.21, 0, 1.17) trong hệ thế giới.
- Các suite gốc đặt vật di chuyển được trong khoảng x từ -0.25 đến 0.2, y từ -0.3 đến 0.3. Ra ngoài khoảng này tay có thể không với tới.

Khi reset, mỗi vật được đặt ngẫu nhiên (đều) trong hình chữ nhật của vùng, rồi kiểm tra không chồng lên vật khác. Vùng càng rộng thì dữ liệu càng đa dạng, nhưng nếu các vùng đè nhau hoặc vùng quá nhỏ so với vật, sampler sẽ báo lỗi không đặt được. Bát và đĩa cần vùng cách nhau ít nhất khoảng 0.12 m.

`:yaw_rotation` chỉ có tác dụng với fixture (tủ, bếp). Ví dụ tủ gỗ quay mặt về phía robot dùng `(3.14159 3.14159)`. Vật di chuyển được có góc xoay riêng định nghĩa trong class của vật (`self.rotation`, `self.rotation_axis`).

## 6. Predicate: điều kiện ban đầu và mục tiêu

Định nghĩa ở `libero/libero/envs/predicates/` và `libero/libero/envs/object_states/base_object_states.py`. Chỉ các predicate trong `VALIDATE_PREDICATE_FN_DICT` dùng được trong `:goal`.

| Predicate | Ý nghĩa chính xác trong code | Dùng ở |
|---|---|---|
| `(On A B)` với B là vật | A chạm B, tâm A không thấp hơn tâm B, khoảng cách ngang giữa hai tâm < 3 cm | init, goal |
| `(On A vùng_bàn)` | Đặt A trong vùng lúc reset | init |
| `(On A vùng_của_vật)` | A nằm trên site của vật, ví dụ `wooden_cabinet_1_top_side`, `flat_stove_1_cook_region` | init, goal |
| `(In A vùng_của_vật)` | A chạm vật chứa và tâm A nằm trong hộp của site, ví dụ `basket_1_contain_region`, `wooden_cabinet_1_top_region` | init, goal |
| `(Open X)` / `(Close X)` | Khớp của vật vượt ngưỡng mở/đóng. X có thể là vật (`microwave_1`) hoặc vùng ngăn kéo (`wooden_cabinet_1_top_region`) | init, goal |
| `(Turnon X)` / `(Turnoff X)` | Khớp núm vượt ngưỡng bật/tắt, ví dụ `flat_stove_1`, `faucet_1` | init, goal |
| `(Up A)` | Tâm A cao hơn z = 1.0 m (thế giới) | goal |
| `(True)`, `(False)` | Luôn đúng / luôn sai | goal |

Không dùng được: `Stack`, `InContact`, `Temporal` (bị comment trong `VALIDATE_PREDICATE_FN_DICT`), cũng không có `Or`/`Not`.

Ví dụ mục tiêu lấy từ các suite gốc:

```lisp
(And (On akita_black_bowl_1 plate_1))
(And (In alphabet_soup_1 basket_1_contain_region) (In cream_cheese_1 basket_1_contain_region))
(And (Open wooden_cabinet_1_middle_region))
(And (Close white_cabinet_1_bottom_region) (In akita_black_bowl_1 white_cabinet_1_bottom_region))
(And (In white_yellow_mug_1 microwave_1_heating_region) (Close microwave_1))
(And (Turnon flat_stove_1) (On moka_pot_1 flat_stove_1_cook_region))
(And (On wine_bottle_1 wooden_cabinet_1_top_side))
```

Lưu ý:

- `:goal` đã đúng ngay lúc reset thì task vô nghĩa. `make-init` sẽ bỏ các trạng thái như vậy.
- `(On A B)` đòi hai tâm lệch nhau dưới 3 cm, nên đặt vật lệch mép đĩa sẽ không tính là thành công.
- Muốn đặt vật trong ngăn kéo lúc đầu thì dùng `(In vật tủ_1_top_region)` trong `:init`. Muốn ngăn kéo mở sẵn thì thêm `(Open tủ_1_top_region)`.

## 7. Ba cách sinh file BDDL

### Cách 1: spec YAML (repo này)

```yaml
scene: cream_cheese_kitchen_scene
workspace: kitchen_table
language: put the cream cheese on the plate
fixtures:
  kitchen_table: 1
  wooden_cabinet: 1
objects:
  cream_cheese: 1
  plate: 1
  akita_black_bowl: 1
regions:
  wooden_cabinet_init_region:
    center: [0.0, -0.30]
    half_len: 0.01
    yaw: [180, 180]
  cream_cheese_init_region:
    center: [0.05, -0.05]
    half_len: 0.03
  plate_init_region:
    center: [0.0, 0.18]
    half_len: 0.02
  akita_black_bowl_init_region:
    center: [-0.15, 0.05]
    half_len: 0.02
init:
  - [On, wooden_cabinet_1, kitchen_table_wooden_cabinet_init_region]
  - [On, cream_cheese_1, kitchen_table_cream_cheese_init_region]
  - [On, plate_1, kitchen_table_plate_init_region]
  - [On, akita_black_bowl_1, kitchen_table_akita_black_bowl_init_region]
objects_of_interest: [cream_cheese_1, plate_1]
goal:
  - [On, cream_cheese_1, plate_1]
```

```bash
python -m libero_sim make-task --spec tasks/specs/cream_cheese_on_plate.yaml
```

`center` là tâm vùng, `half_len` là nửa cạnh (vùng vuông), `yaw` tính bằng độ, `target` mặc định là bàn. Lệnh này dựng một scene class rồi gọi đúng hai hàm của LIBERO ở cách 2.

### Cách 2: Python, như LIBERO làm

Đây là cách nhóm LIBERO dùng để sinh 130 task (`libero/libero/benchmark/mu_creation.py`, `scripts/create_libero_task_example.py`). Scene ("MU", initial scene template) được đăng ký bằng `@register_mu`, tên khóa là tên class đổi sang snake_case (`KitchenScene1` thành `kitchen_scene1`). Một scene dùng được cho nhiều task.

```python
import numpy as np

from libero.libero.utils.bddl_generation_utils import get_xy_region_kwargs_list_from_regions_info
from libero.libero.utils.mu_utils import InitialSceneTemplates, register_mu
from libero.libero.utils.task_generation_utils import generate_bddl_from_task_info, register_task_info


@register_mu(scene_type="kitchen")
class MyKitchenScene(InitialSceneTemplates):
    def __init__(self):
        super().__init__(
            workspace_name="kitchen_table",
            fixture_num_info={"kitchen_table": 1, "wooden_cabinet": 1},
            object_num_info={"akita_black_bowl": 1, "plate": 1},
        )

    def define_regions(self):
        self.regions.update(self.get_region_dict(region_centroid_xy=[0.0, -0.30], region_name="wooden_cabinet_init_region", target_name=self.workspace_name, region_half_len=0.01, yaw_rotation=(np.pi, np.pi)))
        self.regions.update(self.get_region_dict(region_centroid_xy=[0.0, 0.0], region_name="akita_black_bowl_init_region", target_name=self.workspace_name, region_half_len=0.025))
        self.regions.update(self.get_region_dict(region_centroid_xy=[0.0, 0.25], region_name="plate_init_region", target_name=self.workspace_name, region_half_len=0.025))
        self.xy_region_kwargs_list = get_xy_region_kwargs_list_from_regions_info(self.regions)

    @property
    def init_states(self):
        return [
            ("On", "akita_black_bowl_1", "kitchen_table_akita_black_bowl_init_region"),
            ("On", "plate_1", "kitchen_table_plate_init_region"),
            ("On", "wooden_cabinet_1", "kitchen_table_wooden_cabinet_init_region"),
        ]


register_task_info(
    "open the top drawer and put the bowl inside",
    scene_name="my_kitchen_scene",
    objects_of_interest=["wooden_cabinet_1", "akita_black_bowl_1"],
    goal_states=[("Open", "wooden_cabinet_1_top_region"), ("In", "akita_black_bowl_1", "wooden_cabinet_1_top_region")],
)
register_task_info(
    "put the bowl on top of the cabinet",
    scene_name="my_kitchen_scene",
    objects_of_interest=["wooden_cabinet_1", "akita_black_bowl_1"],
    goal_states=[("On", "akita_black_bowl_1", "wooden_cabinet_1_top_side")],
)
files, failures = generate_bddl_from_task_info(folder="tasks/bddl")
print(files, failures)
```

Các điểm cần nhớ:

- `register_task_info` kiểm tra `objects_of_interest` phải là tên thể hiện có trong scene, sai sẽ ném `ValueError`.
- `goal_states` được tự bọc trong `And`.
- `generate_bddl_from_task_info` nuốt mọi exception và trả về trong `failures`. Nếu `failures` khác rỗng, gọi thẳng hàm generator để xem lỗi thật.
- `MU_DICT` là biến toàn cục: đăng ký hai scene trùng tên thì scene sau đè scene trước.

### Cách 3: viết tay

Copy một file trong `libero/libero/bddl_files/` rồi sửa. Hợp khi chỉ đổi vị trí hay đổi mục tiêu. Kiểm tra cú pháp bằng:

```bash
python -c "from libero.libero.envs.bddl_utils import robosuite_parse_problem as p; import json; print(json.dumps(p('tasks/bddl/X.bddl'), indent=1, default=str))"
```

### Kiểm tra scene

```bash
python -m libero_sim show --bddl tasks/bddl/<TASK>.bddl
python -m libero_sim show --bddl tasks/bddl/<TASK>.bddl --viewer
```

Lệnh in vị trí đầu tay và từng vật, lưu ảnh agentview | wrist vào `videos/scene.png`. Đổi `--seed` để xem các cách đặt khác nhau.

## 8. Init states

Khi eval, LIBERO không đặt vật ngẫu nhiên mà nạp lần lượt các trạng thái cố định để kết quả tái lập được:

```python
init_states = benchmark_instance.get_task_init_states(task_id)
env.reset()
env.set_init_state(init_states[episode_idx])
```

File `.pruned_init` là `torch.save` của một mảng numpy `(N, D)` float64, mỗi hàng là `env.sim.get_state().flatten()` (time, qpos, qvel). D phụ thuộc số vật trong scene, ví dụ libero_spatial là 92. Suite gốc có 50 hàng mỗi task. LIBERO không công bố script tạo các file này.

Repo này có lệnh tương đương:

```bash
python -m libero_sim make-init --bddl tasks/bddl/<TASK>.bddl --num 50
```

Mỗi lần thử: reset để sampler đặt vật, lưu trạng thái, chạy 20 bước đứng yên rồi bỏ trạng thái nếu mục tiêu đã đạt sẵn, có vật rơi khỏi bàn, hoặc vật còn trượt nhanh hơn 2 cm/s. File ghi ra `tasks/init/<tên BDDL>.pruned_init`. `rollout`, `eval`, `--bddl` tự tìm file ở đó, rồi tìm file cùng tên trong `init_files` của LIBERO (nên file BDDL lấy từ suite gốc sẽ dùng init states gốc), hoặc truyền `--init-states`. Mất khoảng 3.5 giây mỗi trạng thái trên CPU 4 nhân.

Đổi bất cứ gì trong `:objects`/`:fixtures` thì D đổi theo, phải sinh lại init states (và thu lại demo).

## 9. Thu demo

Demo thô gồm `states` (trạng thái MuJoCo trước mỗi action) và `actions`, giống file `demo.hdf5` mà `collect_demonstration.py` của LIBERO ghi ra.

| Cách | Lệnh | Ghi chú |
|---|---|---|
| Bàn phím | `python -m libero_sim teleop --bddl ... --out data/x_raw.hdf5 --num-demos 50` | W/S, A/D, R/F tịnh tiến; Z X, T G, C V xoay; Space đóng/mở; Q bỏ; Esc thoát. Tự lưu khi task xong. |
| Script tự động | `python -m libero_sim collect --bddl ... --out data/x_raw.hdf5 --num-demos 50` | Đọc `(On A B)` hoặc `(In A B)` trong `:goal`, gắp A đặt lên B. Chỉ hợp với task pick-and-place một bước. Chỉnh điểm gắp trong `GRASP_OFFSETS` ở `libero_sim/scripted.py`. |
| SpaceMouse (cách gốc) | `python scripts/collect_demonstration.py --bddl-file ... --device spacemouse --num-demonstration 50` trong repo LIBERO | Cần chuột 3D 3Dconnexion. `--device keyboard` cũng có nhưng phải chạy cửa sổ robosuite. |

Task nhiều bước (mở ngăn kéo rồi bỏ bát vào, bật bếp rồi đặt nồi) cần teleop, hoặc viết policy riêng như `PickPlacePolicy` và truyền vào `collect_scripted` trong `libero_sim/collect.py`.

Demo nên đứng yên vài bước đầu. `build` (giống `create_dataset.py`) bỏ 5 bước đầu, nên `states[0]` trong dataset là trạng thái ở bước thứ 5. Nếu lúc đó tay đang chạy nhanh, replay từ `states[0]` sẽ lệch vì trạng thái nội của gripper và controller không nằm trong `states`. `PickPlacePolicy` vì vậy đứng yên 10 bước đầu (`idle_steps`).

LIBERO dùng 50 demo cho mỗi task. Demo libero_spatial dài khoảng 86 đến 171 bước, task dài của libero_10 dài hơn nhiều.

## 10. Tạo dataset HDF5

```bash
python -m libero_sim build --raw data/x_raw.hdf5
python -m libero_sim inspect --file data/x_demo.hdf5
python -m libero_sim replay --bddl tasks/bddl/<TASK>.bddl --file data/x_demo.hdf5 --demo 0
```

`build` làm giống `scripts/create_dataset.py` của LIBERO: replay từng action từ trạng thái đầu, render agentview và eye_in_hand 128x128, bỏ demo không thành công. Cấu trúc file:

```
data/                       attrs: env_name, env_args, problem_info, bddl_file_name, bddl_file_content, num_demos, total
  demo_0/                   attrs: num_samples, init_state, model_file
    actions                 (T, 7)
    states                  (T, D)
    robot_states            (T, 9)
    rewards, dones          (T,)
    obs/
      agentview_rgb         (T, 128, 128, 3) uint8
      eye_in_hand_rgb       (T, 128, 128, 3) uint8
      joint_states          (T, 7)
      gripper_states        (T, 2)
      ee_states, ee_pos, ee_ori
```

Ảnh lưu theo quy ước OpenGL (lộn ngược), muốn xem đúng chiều thì dùng `img[::-1, ::-1]`. Cách gốc của LIBERO: `python scripts/create_dataset.py --demo-file demo.hdf5 --use-camera-obs`.

## 11. Đánh giá policy và đăng ký vào suite

Chạy eval trực tiếp trên file BDDL, không cần sửa LIBERO:

```bash
python -m libero_sim eval --bddl tasks/bddl/A.bddl tasks/bddl/B.bddl --policy my_pkg.my_policy:MyPolicy --episodes 20
```

Mỗi episode nạp một init state theo thứ tự, chạy tối đa 600 bước (mức mặc định khi task không thuộc suite nào), thành công khi `env.check_success()` đúng.

Muốn task xuất hiện trong `benchmark.get_benchmark_dict()` để dùng code train/eval của LIBERO (`libero/lifelong/main.py`), có hai cách.

Cách nhanh, thêm vào suite có sẵn:

1. Copy `.bddl` vào `libero/libero/bddl_files/<suite>/`.
2. Copy `.pruned_init` vào `libero/libero/init_files/<suite>/`, cùng tên.
3. Thêm tên (không đuôi) vào danh sách `<suite>` trong `libero/libero/benchmark/libero_suite_task_map.py`.
4. Đặt dataset ở `<datasets>/<suite>/<tên>_demo.hdf5`.

Cách sạch, tạo suite riêng mà không sửa LIBERO:

```python
from libero.libero import benchmark
from libero.libero.benchmark import Benchmark, Task, register_benchmark

MY_TASKS = {
    "CREAM_CHEESE_KITCHEN_SCENE_put_the_cream_cheese_on_the_plate": "put the cream cheese on the plate",
}


@register_benchmark
class MY_SUITE(Benchmark):
    def __init__(self, task_order_index=0):
        super().__init__(task_order_index=task_order_index)
        self.name = "my_suite"
        self.tasks = [
            Task(
                name=n,
                language=language,
                problem="Libero",
                problem_folder="my_suite",
                bddl_file=f"{n}.bddl",
                init_states_file=f"{n}.pruned_init",
            )
            for n, language in MY_TASKS.items()
        ]
        self.n_tasks = len(self.tasks)


suite = benchmark.get_benchmark_dict()["my_suite"]()
print(suite.get_task_bddl_file_path(0))
```

`get_task_bddl_file_path` và `get_task_init_states` ghép đường dẫn từ `~/.libero/config.yaml` (`bddl_files`, `init_states`) với `problem_folder`, nên vẫn phải đặt file vào `<bddl_files>/my_suite/` và `<init_states>/my_suite/`, hoặc trỏ hai khóa đó sang thư mục của bạn. Câu lệnh được truyền trực tiếp vì hàm `grab_language_from_filename` của LIBERO cắt cứng 7 ký tự sau chữ `SCENE` (đúng với `KITCHEN_SCENE3_`), nên với tên như `CREAM_CHEESE_KITCHEN_SCENE_` nó cắt mất chữ đầu. Nếu dùng cách nhanh ở trên (thêm vào suite có sẵn), hãy đặt tên scene kết thúc bằng `SCENE` và một chữ số, ví dụ `MY_KITCHEN_SCENE1`, để câu lệnh suy ra từ tên file vẫn đúng.

## 12. Ví dụ đầu cuối

Task "put the cream cheese on the plate": bếp, tủ gỗ làm fixture, hộp cream cheese, đĩa và một bát làm vật gây nhiễu. File có sẵn: `tasks/specs/cream_cheese_on_plate.yaml`, `tasks/bddl/CREAM_CHEESE_KITCHEN_SCENE_put_the_cream_cheese_on_the_plate.bddl`, `tasks/init/CREAM_CHEESE_KITCHEN_SCENE_put_the_cream_cheese_on_the_plate.pruned_init`.

```bash
source .venv/bin/activate
T=tasks/bddl/CREAM_CHEESE_KITCHEN_SCENE_put_the_cream_cheese_on_the_plate.bddl

python -m libero_sim make-task --spec tasks/specs/cream_cheese_on_plate.yaml
python -m libero_sim show      --bddl $T
python -m libero_sim make-init --bddl $T --num 50
python -m libero_sim collect   --bddl $T --out data/cream_raw.hdf5 --num-demos 50
python -m libero_sim build     --raw data/cream_raw.hdf5
python -m libero_sim inspect   --file data/cream_demo.hdf5
python -m libero_sim eval      --bddl $T --policy libero_sim.scripted:PickPlacePolicy --episodes 20
```

Kết quả chạy thử trên CPU 4 nhân không GPU:

| Bước | Kết quả |
|---|---|
| `make-task` | Sinh BDDL với problem `LIBERO_Kitchen_Tabletop_Manipulation` |
| `show` | cream_cheese_1 ở (0.05, -0.05, 0.91), plate_1 ở (-0.02, 0.16, 0.90) |
| `make-init --num 50` | 50 trạng thái, mỗi trạng thái 64 số |
| `collect --num-demos 4` | 4/4 thành công, 128 đến 134 bước, khoảng 14 giây mỗi demo |
| `build` | 4/4 demo replay thành công, ảnh 128x128 |
| `eval` với policy script | 3/3 episode thành công |

Khi thay bằng task của bạn, thường chỉ cần sửa file YAML: đổi `objects`, `regions`, `init`, `goal`, `language`.

## 13. Mở rộng: đồ vật, predicate, scene mới

### Thêm đồ vật mới

1. Tạo thư mục `libero/libero/assets/stable_hope_objects/<tên>/` chứa `<tên>.xml` (MJCF có body `object`, geom va chạm, và các site `bottom_site`, `top_site`, `horizontal_radius_site` như các vật sẵn có) cùng mesh `.obj`/`.msh`.
2. Đăng ký class:

```python
from libero.libero.envs.base_object import register_object
from libero.libero.envs.objects.hope_objects import HopeBaseObject


@register_object
class GreenCup(HopeBaseObject):
    def __init__(self, name="green_cup", obj_name="green_cup"):
        super().__init__(name, obj_name)
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
```

Tên loại là tên class đổi sang snake_case (`GreenCup` thành `green_cup`). File định nghĩa phải được import trước khi tạo env, ví dụ import trong script chạy của bạn. Vật cần vùng riêng (như lòng giỏ) thì thêm site trong MJCF và khai báo trong `get_affordance_regions` (`libero/libero/utils/object_utils.py`).

### Thêm predicate mới

```python
from libero.libero.envs.predicates import VALIDATE_PREDICATE_FN_DICT
from libero.libero.envs.predicates.base_predicates import UnaryAtomic


class Lifted(UnaryAtomic):
    def __call__(self, arg):
        return arg.get_geom_state()["pos"][2] > 0.98


VALIDATE_PREDICATE_FN_DICT["lifted"] = Lifted()
```

Sau đó dùng `(And (Lifted cream_cheese_1))` trong `:goal` (đã thử: sai lúc reset, đúng khi nhấc hộp lên z = 1.05). Parser đổi tên predicate sang chữ thường nên khóa phải viết thường, và đoạn đăng ký phải chạy trước khi tạo env. Predicate nhận `ObjectState`, có các hàm `get_geom_state()`, `check_contact(other)`, `check_contain(other)`, `check_ontop(other)`, `get_joint_state()`.

### Thêm problem class mới

Kế thừa `BDDLBaseDomain`, đặt `self.workspace_name`, offset bàn, `scene_xml`, rồi `@register_problem`. Dùng `libero/libero/envs/problems/libero_kitchen_tabletop_manipulation.py` làm mẫu. Tên class viết thường phải trùng `(problem ...)` trong BDDL. Hầu hết task mới không cần bước này.

## 14. Lỗi hay gặp

| Lỗi | Nguyên nhân | Sửa |
|---|---|---|
| `AssertionError: Problem name mismatched` hoặc `KeyError` ở `TASK_MAPPING` | `(problem X)` không khớp class nào | Dùng một tên trong bảng mục 3 |
| `KeyError` ở `OBJECTS_DICT` | Sai tên loại vật | Xem mục 4 |
| `Error!! ... not having valid objects` | `objects_of_interest` không phải tên thể hiện | Dùng `plate_1` chứ không phải `plate` |
| `generate_bddl_from_task_info` trả về `failures` | Exception bị nuốt, thường do sai tên vùng hoặc thiếu bàn trong fixtures | Gọi thẳng `kitchen_table_task_suites_generator(...)` để xem traceback |
| `RandomizationError: Cannot place all objects` | Vùng chồng nhau hoặc quá chật | Nới `half_len`, tách xa vùng |
| Thành công ngay bước đầu | `:goal` đã đúng lúc reset | Đổi vị trí ban đầu, `make-init` sẽ báo |
| `set_init_state` lỗi kích thước | File init cũ không khớp scene sau khi sửa BDDL | Chạy lại `make-init` |
| YAML đọc `On` thành `True` | YAML 1.1 coi On/Off là boolean | `make-task` đã tự đổi lại, nếu tự đọc YAML thì đặt trong dấu nháy |
| `torch.load` báo `weights_only` | torch 2.6 trở lên | `torch.load(path, weights_only=False)` |
| LIBERO hỏi đường dẫn khi import lần đầu | Chưa có `~/.libero/config.yaml` | `python -m libero_sim setup` |
| Không render được trên Linux không màn hình | Thiếu EGL | `apt-get install libegl1`, `export MUJOCO_GL=egl` |
