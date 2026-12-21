from pathlib import Path

import numpy as np
import yaml


YAML_BOOLS = {True: "On", False: "Off"}


def _clean(value):
    if isinstance(value, bool):
        return YAML_BOOLS[value]
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    return value


def load_spec(path):
    with open(path) as f:
        return _clean(yaml.safe_load(f))


def _scene_class(spec):
    from libero.libero.utils.bddl_generation_utils import get_xy_region_kwargs_list_from_regions_info
    from libero.libero.utils.mu_utils import MU_DICT, InitialSceneTemplates

    workspace = spec["workspace"]
    regions = spec.get("regions", {})
    init = [tuple(s) for s in spec["init"]]

    class SpecScene(InitialSceneTemplates):
        def __init__(self):
            super().__init__(
                workspace_name=workspace,
                fixture_num_info=spec.get("fixtures", {workspace: 1}),
                object_num_info=spec["objects"],
            )

        def define_regions(self):
            for name, region in regions.items():
                yaw = region.get("yaw", [0.0, 0.0])
                self.regions.update(
                    self.get_region_dict(
                        region_centroid_xy=list(region["center"]),
                        region_name=name,
                        target_name=region.get("target", self.workspace_name),
                        region_half_len=region.get("half_len", 0.02),
                        yaw_rotation=(float(np.deg2rad(yaw[0])), float(np.deg2rad(yaw[1]))),
                    )
                )
            self.xy_region_kwargs_list = get_xy_region_kwargs_list_from_regions_info(self.regions)

        @property
        def init_states(self):
            return init

    MU_DICT[spec["scene"].lower()] = SpecScene
    return SpecScene


def generate_bddl(spec, out_dir):
    from libero.libero.utils import task_generation_utils as tg

    _scene_class(spec)
    tg.TASK_INFO.clear()
    tg.register_task_info(
        spec["language"],
        scene_name=spec["scene"],
        objects_of_interest=spec.get("objects_of_interest", []),
        goal_states=[tuple(g) for g in spec["goal"]],
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, failures = tg.generate_bddl_from_task_info(folder=str(out_dir))
    if failures or not files:
        raise RuntimeError(f"Không sinh được BDDL cho {spec['scene']}: {failures}")
    return Path(files[0])
