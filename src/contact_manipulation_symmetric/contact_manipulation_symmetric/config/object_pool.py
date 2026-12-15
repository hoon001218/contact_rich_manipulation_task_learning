"""Physical object counts shared by the scene sampler and the USD pool."""

import math
import os


# Resolve the capacity once, before the simulator builds or clones any bodies.
MIN_ACTIVE_ASSET_TYPES = 4
try:
    MAX_ACTIVE_OBJECTS = int(os.environ.get("CONTACT_MANIPULATION_NUM_OBJECTS", "15"))
except ValueError as error:
    raise ValueError("CONTACT_MANIPULATION_NUM_OBJECTS must be an integer.") from error
if MAX_ACTIVE_OBJECTS < MIN_ACTIVE_ASSET_TYPES:
    raise ValueError(f"CONTACT_MANIPULATION_NUM_OBJECTS must be at least {MIN_ACTIVE_ASSET_TYPES}.")

# Full density requests 15 objects by default. Smaller probes can lower the cap.
MIN_ACTIVE_OBJECTS = min(15, MAX_ACTIVE_OBJECTS)
# The unique Target leaves 14 bodies to sample from at least four other
# types at full density. Preserve the historical sizing for custom caps.
_default_copies = 4 if MAX_ACTIVE_OBJECTS == 15 else math.ceil(
    (MAX_ACTIVE_OBJECTS - 1) / (MIN_ACTIVE_ASSET_TYPES - 1)
)
OBJECT_COPIES_PER_ASSET = int(os.environ.get("CONTACT_MANIPULATION_POOL_COPIES", _default_copies))
if OBJECT_COPIES_PER_ASSET < 1:
    raise ValueError("CONTACT_MANIPULATION_POOL_COPIES must be positive.")

# Only YCB colliders are overridden. "usd" restores the authored values.
_ycb_mm = os.environ.get("CONTACT_MANIPULATION_YCB_CONTACT_MM", "5")
YCB_CONTACT_OFFSET_M = None if _ycb_mm.lower() == "usd" else float(_ycb_mm) / 1000
if YCB_CONTACT_OFFSET_M is not None and not (0 < YCB_CONTACT_OFFSET_M < math.inf):
    raise ValueError("CONTACT_MANIPULATION_YCB_CONTACT_MM must be finite and positive.")
