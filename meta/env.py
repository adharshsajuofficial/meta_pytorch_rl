"""
SysDiagEnv-v0 — Custom Gymnasium Environment
=============================================
A diagnostic sequencing environment where the agent must execute actions
in a strict order (0 → 1 → 2) to advance through system states (0 → 1 → 2 → 3).

Spaces
------
- Observation space : Discrete(4)  — states {0, 1, 2, 3}
- Action space      : Discrete(3)  — actions {0, 1, 2}

Transitions
-----------
  current_state | correct_action | next_state | reward
  -------------------------------------------------------
       0        |       0        |     1      |  +0.5
       1        |       1        |     2      |  +0.5
       2        |       2        |     3      |  +1.0  (terminal)
  any state     |  wrong action  | unchanged  |  -0.1

Episode ends when:
  - The agent reaches state 3 (terminated = True), or
  - 10 steps elapse without reaching state 3 (truncated = True).
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class SysDiagEnv(gym.Env):
    """
    SysDiagEnv-v0

    The agent diagnoses a system by executing three diagnostics in the correct
    order.  Each state represents a diagnosis checkpoint; the goal is to reach
    the final state (3) by issuing actions 0, 1, and 2 in sequence.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    # Correct action required at each state to advance
    _CORRECT_ACTION = {0: 0, 1: 1, 2: 2}
    _TERMINAL_STATE = 3
    _MAX_STEPS = 10

    def __init__(self, render_mode=None):
        super().__init__()

        self.observation_space = spaces.Discrete(4)   # states: 0, 1, 2, 3
        self.action_space = spaces.Discrete(3)         # actions: 0, 1, 2

        self.render_mode = render_mode

        # Internal state
        self._state: int = 0
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self._state = 0
        self._step_count = 0

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(
                f"Action {action!r} is invalid. "
                f"Valid actions: 0, 1, 2."
            )

        self._step_count += 1
        terminated = False
        truncated = False

        # Determine whether the action is correct for the current state
        correct = self._CORRECT_ACTION.get(self._state)

        if correct is not None and action == correct:
            # Correct action — advance state
            self._state += 1

            if self._state == self._TERMINAL_STATE:
                reward = 1.0        # Task complete
                terminated = True
            else:
                reward = 0.5        # Partial progress
        else:
            # Wrong action — penalise, stay in current state
            reward = -0.1

        # Truncate if the step budget is exhausted (and not already done)
        if not terminated and self._step_count >= self._MAX_STEPS:
            truncated = True

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> int:
        return int(self._state)

    def _get_info(self) -> dict:
        return {
            "state": self._state,
            "step": self._step_count,
            "steps_remaining": self._MAX_STEPS - self._step_count,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode == "human":
            self._render_frame()

    def _render_frame(self):
        state_labels = {
            0: "IDLE",
            1: "DIAG_1_DONE",
            2: "DIAG_2_DONE",
            3: "COMPLETE",
        }
        label = state_labels.get(self._state, "UNKNOWN")
        print(
            f"[SysDiagEnv] Step {self._step_count:>2}/{self._MAX_STEPS} | "
            f"State: {self._state} ({label})"
        )

    def close(self):
        pass


# ===========================================================================
# Registry
# ===========================================================================

gym.register(
    id="SysDiagEnv-v0",
    entry_point=f"{__name__}:SysDiagEnv",   # resolves correctly when imported
    max_episode_steps=SysDiagEnv._MAX_STEPS,
    reward_threshold=2.0,   # optimal episode: +0.5 +0.5 +1.0
)
