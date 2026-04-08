"""
test_random.py
==============
Runs 5 episodes of SysDiagEnv-v0 using random actions (env.action_space.sample()).
Prints state, action, reward, and terminal status for every step so you can
visually verify the environment logic.
"""

import env  # registers SysDiagEnv-v0 as a side-effect of import
import gymnasium as gym

# ── colour helpers (gracefully degrade on terminals without ANSI) ──────────
try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    GREEN  = Fore.GREEN
    YELLOW = Fore.YELLOW
    RED    = Fore.RED
    CYAN   = Fore.CYAN
    BOLD   = Style.BRIGHT
    RESET  = Style.RESET_ALL
except ImportError:
    GREEN = YELLOW = RED = CYAN = BOLD = RESET = ""

# ── constants ─────────────────────────────────────────────────────────────
NUM_EPISODES = 5
ENV_ID       = "SysDiagEnv-v0"

STATE_LABELS = {
    0: "IDLE",
    1: "DIAG_1_DONE",
    2: "DIAG_2_DONE",
    3: "COMPLETE",
}

def reward_colour(r: float) -> str:
    if r > 0:
        return GREEN
    if r < 0:
        return RED
    return YELLOW

def terminal_tag(terminated: bool, truncated: bool) -> str:
    if terminated:
        return f"{GREEN}TERMINATED ✓{RESET}"
    if truncated:
        return f"{YELLOW}TRUNCATED  ✗{RESET}"
    return "running…"

# ── main ──────────────────────────────────────────────────────────────────

def run():
    environment = gym.make(ENV_ID)

    for episode in range(1, NUM_EPISODES + 1):
        obs, info = environment.reset()
        episode_reward = 0.0
        step = 0

        print(f"\n{'═' * 62}")
        print(f"{BOLD}{CYAN}  Episode {episode}/{NUM_EPISODES}  ·  {ENV_ID}{RESET}")
        print(f"{'═' * 62}")
        print(
            f"  {'Step':>4}  {'State':>14}  {'Action':>6}  "
            f"{'Reward':>7}  {'Status'}"
        )
        print(f"  {'─'*4}  {'─'*14}  {'─'*6}  {'─'*7}  {'─'*20}")

        # Initial state row
        state_label = STATE_LABELS.get(obs, str(obs))
        print(
            f"  {'  0':>4}  {obs} ({state_label:>10})  "
            f"{'  —':>6}  {'    —':>7}  (reset)"
        )

        terminated = truncated = False

        while not (terminated or truncated):
            action = environment.action_space.sample()
            next_obs, reward, terminated, truncated, info = environment.step(action)
            episode_reward += reward
            step += 1

            state_label = STATE_LABELS.get(next_obs, str(next_obs))
            rc = reward_colour(reward)
            print(
                f"  {step:>4}  {next_obs} ({state_label:>10})  "
                f"{action:>6}  {rc}{reward:>+7.2f}{RESET}  "
                f"{terminal_tag(terminated, truncated)}"
            )
            obs = next_obs

        print(f"  {'─'*4}  {'─'*14}  {'─'*6}  {'─'*7}  {'─'*20}")
        outcome = "SUCCESS 🏁" if terminated else "TIMEOUT ⏰"
        print(
            f"  {BOLD}Episode total: {rc}{episode_reward:>+.2f}{RESET}  "
            f"·  Steps: {step}  ·  {outcome}"
        )

    environment.close()
    print(f"\n{'═' * 62}\n  Done — {NUM_EPISODES} episodes complete.\n{'═' * 62}\n")


if __name__ == "__main__":
    run()
