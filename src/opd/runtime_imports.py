"""Process boundary for optional backends installed in the inference image."""
import sys

TRAINING_ONLY_PACKAGES=('mindspeed','mindspeed_mm','megatron','modelopt')


def isolate_controller_imports():
    # The fixed image installs editable training packages independently of
    # PYTHONPATH. Mark them unavailable in controller/inference processes so
    # verl's optional-engine discovery cannot patch Torch or register NVIDIA
    # quantization operators. The MM backend runs in a fresh Python process;
    # it receives its own pinned paths and does not inherit this module cache.
    loaded=[name for name,value in sys.modules.items()
            if value is not None and name.split('.')[0] in TRAINING_ONLY_PACKAGES]
    if loaded:raise RuntimeError('Training-only package imported before process isolation: '+repr(loaded[:8]))
    for name in TRAINING_ONLY_PACKAGES:sys.modules[name]=None
