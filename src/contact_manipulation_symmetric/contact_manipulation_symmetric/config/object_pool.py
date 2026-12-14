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
# The Target's type cannot repeat. Distribute the other 14 objects over at
# least three types, reserving five copies of each possible type by default.
OBJECT_COPIES_PER_ASSET = math.ceil((MAX_ACTIVE_OBJECTS - 1) / (MIN_ACTIVE_ASSET_TYPES - 1))
