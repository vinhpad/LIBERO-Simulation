import importlib

import numpy as np


class Policy:
    def reset(self, task):
        pass

    def act(self, obs, task):
        raise NotImplementedError


class ZeroPolicy(Policy):
    def act(self, obs, task):
        return np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)


class RandomPolicy(Policy):
    def __init__(self, scale=0.5, seed=0):
        self.scale = scale
        self.rng = np.random.default_rng(seed)

    def act(self, obs, task):
        action = self.rng.uniform(-self.scale, self.scale, size=7)
        action[-1] = self.rng.choice([-1.0, 1.0])
        return action.astype(np.float32)


class ReplayPolicy(Policy):
    def __init__(self, actions):
        self.actions = np.asarray(actions)
        self.t = 0

    def reset(self, task):
        self.t = 0

    def act(self, obs, task):
        if self.t >= len(self.actions):
            return ZeroPolicy().act(obs, task)
        action = self.actions[self.t]
        self.t += 1
        return action


BUILTIN = {"zero": ZeroPolicy, "random": RandomPolicy}


def load_policy(spec, **kwargs):
    if spec in BUILTIN:
        return BUILTIN[spec](**kwargs)
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError("Policy phải là 'zero', 'random' hoặc 'module.path:ClassName'")
    cls = getattr(importlib.import_module(module_name), attr)
    return cls(**kwargs)
