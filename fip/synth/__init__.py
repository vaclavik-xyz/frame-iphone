"""Synthetic stereo views of the phone held in procedural hands (docs/network.md,
"Synthetic renderer").

Torch-free modules: ``phone`` (the slab's geometry and the label rectangle), ``hand``
(an articulated capsule hand and grasps), ``scene`` (sampling a scene), ``labels``
(projecting it into the side cameras, manifest lines). ``render`` (torch) ray-traces a
scene through the KB4 fisheye cameras.
"""
