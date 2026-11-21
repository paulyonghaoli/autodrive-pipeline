# Tracking failure gallery (M9)

Bird's-eye views of identity switches on nuScenes val, chosen by `track.analysis`
(`make track-report`): for each tracker, the two scenes with the most pedestrian swaps in a
crowd (nearest other pedestrian < 1 m, the new id was on another person before), and the two
with the most car and pedestrian tracks lost and re-born (a miss inside the object's span,
then a new track id). One example per scene, at the keyframe of the switch.

Red: the object's ground-truth path over 7 keyframes (3.5 s); black: other ground truth of the
class; squares: tracker boxes the devkit counts at that class's reported threshold (track
mean score ≥ the threshold in the title), one colour per track id, outlined at the switch
keyframe. Grey: that keyframe's lidar returns 0.3–3 m above the road.

Discussed in [tracking.md](../tracking.md).

> **Data:** the lidar points and boxes are derived from [nuScenes](https://www.nuscenes.org)
> (Caesar et al., CVPR 2020, © Motional), licensed under
> [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not under the code's
> license. No camera images.
