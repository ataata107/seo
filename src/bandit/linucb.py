import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class LinUCBArm:
    name: str
    d: int
    alpha: float = 1.0
    A: np.ndarray = field(default=None)
    b: np.ndarray = field(default=None)

    def __post_init__(self):
        self.A = np.identity(self.d)
        self.b = np.zeros(self.d)

    def get_ucb(self, context: np.ndarray) -> float:
        A_inv = np.linalg.inv(self.A)
        theta = A_inv @ self.b
        return float(theta @ context + self.alpha * np.sqrt(context @ A_inv @ context))

    def update(self, context: np.ndarray, reward: float):
        self.A += np.outer(context, context)
        self.b += reward * context


class LinUCBBandit:
    def __init__(self, arms: List[str], context_dim: int, alpha: float = 1.2):
        self.arms = [LinUCBArm(name=arm, d=context_dim, alpha=alpha) for arm in arms]
        self.history: List[dict] = []
        self.round = 0

    def select_arm(self, context: np.ndarray) -> tuple[int, str]:
        ucbs = [arm.get_ucb(context) for arm in self.arms]
        idx = int(np.argmax(ucbs))
        return idx, self.arms[idx].name

    def get_ucb_scores(self, context: np.ndarray) -> dict[str, float]:
        return {arm.name: arm.get_ucb(context) for arm in self.arms}

    def update(self, arm_idx: int, context: np.ndarray, reward: float):
        self.arms[arm_idx].update(context, reward)
        self.history.append({
            "round": self.round,
            "arm": self.arms[arm_idx].name,
            "reward": reward,
        })
        self.round += 1
