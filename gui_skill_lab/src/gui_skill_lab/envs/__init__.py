"""Environment adapters — import to trigger registration."""

from gui_skill_lab.envs.mobilegym_env import MobileGymEnv  # noqa: F401
from gui_skill_lab.envs.stubs import OSWorldEnv, AndroidWorldEnv, MacOSWorldEnv  # noqa: F401
