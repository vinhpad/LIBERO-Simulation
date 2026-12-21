from dataclasses import dataclass, field

RED = (0.85, 0.15, 0.12, 1.0)
GREEN = (0.15, 0.65, 0.2, 1.0)
BLUE = (0.15, 0.3, 0.85, 1.0)
YELLOW = (0.95, 0.8, 0.15, 1.0)
WHITE = (0.93, 0.93, 0.9, 1.0)
BROWN = (0.55, 0.38, 0.22, 1.0)


@dataclass
class ObjectSpec:
    name: str
    kind: str
    size: tuple
    rgba: tuple
    region: tuple
    mass: float = 0.1
    yaw_range: tuple = (-0.6, 0.6)

    @property
    def half_height(self):
        if self.kind == "cube":
            return self.size[0]
        if self.kind == "plate":
            return self.size[1]
        return self.size[1] / 2

    @property
    def footprint(self):
        if self.kind == "plate":
            return self.size[0]
        return self.size[0]


@dataclass
class Task:
    name: str
    language: str
    objects: list
    goal: list
    max_steps: int = 300
    min_distance: float = 0.12
    objects_by_name: dict = field(init=False)

    def __post_init__(self):
        self.objects_by_name = {o.name: o for o in self.objects}


def cube(name, rgba, region, half=0.022):
    return ObjectSpec(name, "cube", (half,), rgba, region, mass=0.08)


def plate(name, region, rgba=WHITE):
    return ObjectSpec(name, "plate", (0.08, 0.006), rgba, region, mass=0.3, yaw_range=(0.0, 0.0))


def basket(name, region, rgba=BROWN):
    return ObjectSpec(name, "basket", (0.085, 0.07, 0.005), rgba, region, mass=0.6, yaw_range=(-0.3, 0.3))


TASKS = {
    t.name: t
    for t in [
        Task(
            "red_cube_on_plate",
            "put the red cube on the plate",
            [
                cube("red_cube", RED, (-0.05, 0.15, -0.25, -0.05)),
                cube("blue_cube", BLUE, (-0.1, 0.15, -0.25, 0.25)),
                plate("plate", (-0.05, 0.12, 0.08, 0.25)),
            ],
            [("on", "red_cube", "plate")],
        ),
        Task(
            "green_cube_in_basket",
            "put the green cube in the basket",
            [
                cube("green_cube", GREEN, (-0.05, 0.15, -0.25, -0.05)),
                cube("yellow_cube", YELLOW, (-0.1, 0.15, -0.25, 0.25)),
                basket("basket", (-0.02, 0.1, 0.1, 0.25)),
            ],
            [("in", "green_cube", "basket")],
        ),
        Task(
            "stack_blue_on_red",
            "stack the blue cube on top of the red cube",
            [
                cube("blue_cube", BLUE, (-0.05, 0.15, -0.25, -0.05)),
                cube("red_cube", RED, (-0.05, 0.15, 0.05, 0.25)),
                cube("green_cube", GREEN, (-0.1, 0.15, -0.25, 0.25)),
            ],
            [("on", "blue_cube", "red_cube")],
        ),
        Task(
            "two_cubes_on_plate",
            "put both the red cube and the green cube on the plate",
            [
                cube("red_cube", RED, (-0.05, 0.15, -0.25, -0.1)),
                cube("green_cube", GREEN, (-0.05, 0.15, -0.05, 0.08)),
                plate("plate", (0.0, 0.12, 0.13, 0.25)),
            ],
            [("on", "red_cube", "plate"), ("on", "green_cube", "plate")],
            max_steps=500,
        ),
    ]
}


def get_task(name):
    if name not in TASKS:
        raise KeyError(f"unknown task {name}, available: {', '.join(TASKS)}")
    return TASKS[name]
