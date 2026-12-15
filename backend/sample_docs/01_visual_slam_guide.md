# Visual SLAM Benchmarking Guide

Visual Simultaneous Localization and Mapping (Visual SLAM) estimates camera trajectories while building a sparse or dense map of an unknown environment. Monocular pipelines such as ORB-SLAM3 rely on visual features and cannot directly observe absolute metric scale without inertial measurements or known scene priors.

When evaluating visual SLAM on recorded and simulated indoor sequences, key diagnostic metrics include Absolute Trajectory Error (ATE), Relative Pose Error (RPE), tracking coverage percentage, and per-frame runtime latency. Low-texture walls, rapid pure rotations, and motion blur are common causes of tracking loss.

Loop closure detection reduces accumulated drift over long trajectories by recognizing previously visited places and running pose-graph optimization. Controlled simulation environments help isolate individual failure modes before testing on physical hardware.
