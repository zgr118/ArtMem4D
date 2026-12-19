"""HaulRig3D-4D Benchmark Taxonomy & Grid Constants (aligned bit-for-bit with the 2 Hz anchor cache).

Maps the 30 native HaulRig3D occupancy classes (0..29, 255=unresolved) into
14 compact benchmark classes:
  0: Free (known observed free space)
  1..13: 13 occupied semantic classes
  255: Ignore / Unknown / Ego Self
"""

from __future__ import annotations

import numpy as np

# Grid geometry matching native HaulRig3D observed_native_v1 (cropped Z < 148 so 1, 2, 4 divide evenly)
GRID_MIN_M = np.array([-25.6, -25.6, -4.9], dtype=np.float32)
NATIVE_SHAPE = (768, 512, 148)
NATIVE_RAW_SHAPE = (768, 512, 149)
NATIVE_VOXEL_M = 0.1

GRID_04_SHAPE = (192, 128, 37)  # 0.4 m
GRID_04_VOXEL_M = 0.4

GRID_02_SHAPE = (384, 256, 74)  # 0.2 m
GRID_02_VOXEL_M = 0.2

IGNORE_INDEX = 255
FREE_CLASS = 0
NUM_CLASSES = 14  # 0=Free, 1..13=Semantic Occupied
MISSING_INSTANCE_ID = np.uint32(0xFFFFFFFF)  # 4294967295

CLASS_NAMES = [
    "Free",          # 0
    "Road",          # 1
    "RoadLine",      # 2
    "Sidewalk",      # 3
    "Terrain",       # 4
    "Vegetation",    # 5
    "Building",      # 6
    "Wall",          # 7
    "Barrier",       # 8  (GuardRail + Fence)
    "PoleSign",      # 9  (Pole + TrafficLight + TrafficSign)
    "Car",           # 10
    "HeavyVehicle",  # 11 (Truck + Bus + Train)
    "VRU",           # 12 (Pedestrian + Rider + Motorcycle + Bicycle)
    "Obstacle",      # 13 (Static + Dynamic + Other: cones, barriers, dropped loads)
]

# Dynamic / foreground classes ("thing" classes for panoptic & flow evaluation)
THING_CLASSES = [10, 11, 12]       # Strictly moving/movable traffic participants
FOREGROUND_CLASSES = [10, 11, 12, 13]
BACKGROUND_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# Lookup table from native HaulRig3D project semantic ID (0..255) -> benchmark class (0..13 or 255)
NATIVE_TO_BENCH = np.full(256, IGNORE_INDEX, dtype=np.uint8)
_MAP_DICT = {
    1: 1,   # Road -> Road
    26: 1,  # Bridge -> Road
    24: 2,  # RoadLine -> RoadLine
    2: 3,   # Sidewalk -> Sidewalk
    10: 4,  # Terrain -> Terrain
    25: 4,  # Ground -> Terrain
    27: 4,  # RailTrack -> Terrain
    29: 4,  # Rock -> Terrain
    9: 5,   # Vegetation -> Vegetation
    3: 6,   # Building -> Building
    4: 7,   # Wall -> Wall
    5: 8,   # Fence -> Barrier
    28: 8,  # GuardRail -> Barrier
    6: 9,   # Pole -> PoleSign
    7: 9,   # TrafficLight -> PoleSign
    8: 9,   # TrafficSign -> PoleSign
    14: 10, # Car -> Car
    15: 11, # Truck -> HeavyVehicle
    16: 11, # Bus -> HeavyVehicle
    17: 11, # Train -> HeavyVehicle
    12: 12, # Pedestrian -> VRU
    13: 12, # Rider -> VRU
    18: 12, # Motorcycle -> VRU
    19: 12, # Bicycle -> VRU
    20: 13, # Static -> Obstacle
    21: 13, # Dynamic -> Obstacle
    22: 13, # Other -> Obstacle
}
for _src, _dst in _MAP_DICT.items():
    NATIVE_TO_BENCH[_src] = _dst

# Priority tie-breaker matching the canonical build_cache_2hz.py verbatim
CLASS_TIE_PRIORITY = np.array([
    0,   # 0 Free
    1,   # 1 Road
    4,   # 2 RoadLine
    2,   # 3 Sidewalk
    1,   # 4 Terrain
    3,   # 5 Vegetation
    3,   # 6 Building
    3,   # 7 Wall
    5,   # 8 Barrier
    6,   # 9 PoleSign
    8,   # 10 Car
    8,   # 11 HeavyVehicle
    10,  # 12 VRU
    9,   # 13 Obstacle
], dtype=np.int32)

# Ordered 8 cab RGB cameras & 5 radars
CAM_NAMES = [
    "camera_front_wide",
    "camera_front_tele",
    "camera_right_front",
    "camera_left_front",
    "camera_right_rear",
    "camera_left_rear",
    "camera_right_cross",
    "camera_left_cross",
]

RADAR_NAMES = [
    "radar_front_long",
    "radar_front_right",
    "radar_front_left",
    "radar_rear_right",
    "radar_rear_left",
]

ANCHOR_INDICES = list(range(0, 200, 5))  # 40 anchors at 2 Hz
