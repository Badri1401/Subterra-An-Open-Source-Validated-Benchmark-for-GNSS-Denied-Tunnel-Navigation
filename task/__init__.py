"""Shared package for the three tunnel-navigation agents.

Subpackages:
    01_oracle              - cheat-mode pure-pursuit baseline (true pose).
    02_belief_space_planner - particle-filter MCL + conservative planner.
    03_rl_partial_obs       - PPO + frame-stack on noisy partial observations.

Shared modules (this package):
    tunnel_geometry - real-data corridor: centerline + bore -> walls, raycast, projection.
    sensors         - LiDAR raycast model + drifting odometry (moderate noise).
    tunnel_env      - Gymnasium env shared by all three agents (80/20 reward).
    viz             - common plotting helpers.
"""
