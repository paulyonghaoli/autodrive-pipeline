"""3D multi-object tracking on the pillar detector's output (M9).

Detections (detect.train's predictions.npz) -> per-scene frames in the global frame
(track.frames) -> a tracker (track.greedy, CenterPoint-style; track.kalman, AB3DMOT-style)
-> a nuScenes tracking submission (track.run) -> the official devkit evaluation
(scripts/track_eval_devkit.py) -> scene-bootstrap intervals from its per-scene counts
(track.bootstrap) -> BEV failure plots (track.gallery).
"""
