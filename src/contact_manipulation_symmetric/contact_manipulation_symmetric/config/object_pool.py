"""Physical object counts shared by the scene sampler and the USD pool."""

import math


# Shared training and playback settings, resolved before USD cloning.
MAX_ACTIVE_OBJECTS = 15
OBJECT_COPIES_PER_ASSET = 4  # 10 asset types × 4 copies = 40 bodies per environment.
YCB_CONTACT_OFFSET_M = 0.005  # Set to None to inherit the YCB USD values.
MIN_ACTIVE_ASSET_TYPES = 4

if type(MAX_ACTIVE_OBJECTS) is not int or MAX_ACTIVE_OBJECTS < MIN_ACTIVE_ASSET_TYPES:
    raise ValueError(f"MAX_ACTIVE_OBJECTS must be an integer of at least {MIN_ACTIVE_ASSET_TYPES}.")
if type(OBJECT_COPIES_PER_ASSET) is not int or OBJECT_COPIES_PER_ASSET < 1:
    raise ValueError("OBJECT_COPIES_PER_ASSET must be a positive integer.")
if YCB_CONTACT_OFFSET_M is not None and not (0 < YCB_CONTACT_OFFSET_M < math.inf):
    raise ValueError("YCB_CONTACT_OFFSET_M must be finite and positive, or None.")

# Bounds at full density. The curriculum can still start with fewer objects.
MIN_ACTIVE_OBJECTS = min(15, MAX_ACTIVE_OBJECTS)
