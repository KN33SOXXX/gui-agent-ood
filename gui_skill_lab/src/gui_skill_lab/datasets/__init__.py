"""Dataset adapters — import to trigger registration."""

from gui_skill_lab.datasets.opencua_adapter import OpenCUAAdapter  # noqa: F401
from gui_skill_lab.datasets.mind2web_adapter import Mind2WebAdapter  # noqa: F401
from gui_skill_lab.datasets.synthetic_adapter import SyntheticOpenCUAAdapter, SyntheticMind2WebAdapter  # noqa: F401
from gui_skill_lab.datasets.stubs import MobileGymAdapter, OSWorldAdapter, AndroidWorldAdapter, MacOSWorldAdapter  # noqa: F401
