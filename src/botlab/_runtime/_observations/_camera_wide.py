"""Resampled wide camera frames (cameraWideProjection.ts mirror).

A fisheye, equirectangular or distorted-pinhole camera has no single
perspective render. The browser draws the scene into a small set of source
faces (up to six 90-degree cube faces, or one frustum for a pinhole) and then
writes every output pixel from the source texel its ray looks up; where each
pixel looks is solved once per configuration by ``_camera_projection``.

This module is the geometry half of that projector, free of any renderer:
which way each source face looks for a given camera orientation, how its
clip range depends on the payload, how a face's z-depth becomes the range
along the face ray, and the nearest / bilinear gather that produces the
output frame. ``_camera.py`` owns the renderer and draws each face through
MuJoCo with the views computed here.

Sampling follows the browser's atlas texture: depth and label ids are
point-sampled so a pixel never gets a value blended from two rays, colour is
bilinear. A pixel without a direction (outside the fisheye circle) reads
opaque black, ``far`` metres, or label id 0.
"""

import math

import numpy as np

from ._camera_projection import CUBE_FACES


def face_views(basis, faces):
    """Where each source face looks, in MuJoCo world coordinates.

    ``basis`` is the camera's orientation in MuJoCo coordinates: its columns
    are the images of the three.js camera axes (x right, y up, z back), so a
    direction given in camera coordinates, like a cube face normal, reaches
    the world as ``basis @ direction``. A cube face is a 90-degree
    perspective view along its normal with the face's image axes; the single
    face of a pinhole is the camera itself.
    """
    basis = np.asarray(basis, dtype=np.float64)
    views = []
    for face in faces:
        if face["cubeFace"] < 0:
            views.append({
                "forward": -basis[:, 2],
                "up": basis[:, 1],
                "tanHalfX": face["tanHalfX"],
                "tanHalfY": face["tanHalfY"],
            })
            continue
        normal, _right, up = CUBE_FACES[face["cubeFace"]]
        views.append({
            "forward": basis @ np.asarray(normal, dtype=np.float64),
            "up": basis @ np.asarray(up, dtype=np.float64),
            "tanHalfX": face["tanHalfX"],
            "tanHalfY": face["tanHalfY"],
        })
    return views


def face_clip_range(config, face, kind):
    """Clip range of a source face camera, in metres.

    A cube face measures distance along the ray, so a hit counts when its
    distance off the camera is within near..far, whatever the angle. The near
    plane moves in by the corner factor, or an oblique hit that is farther
    than ``near`` would be clipped; the range pass drops what turns out
    nearer than ``near``. Colour and label faces, and the pinhole face, keep
    the sensor's own planes.
    """
    if kind != "depth" or face["cubeFace"] < 0:
        return config["near"], config["far"]
    corner = math.hypot(1.0, face["tanHalfX"], face["tanHalfY"])
    return config["near"] / corner, config["far"]


def face_depth_to_range(depth, face, near, far):
    """A depth face's z-depth in metres -> the depth the sensor reports, in metres.

    For a cube face that is the distance along the face ray of each texel
    centre; for a pinhole face it stays the z-depth. A ray farther than
    ``far``, including one that hit nothing, and one nearer than ``near``
    both read ``far``.
    """
    depth = np.asarray(depth, dtype=np.float64)
    missed = (depth < near) | (depth > far)
    if face["cubeFace"] < 0:
        return np.where(missed, far, depth)
    size = depth.shape[1]
    texel = np.arange(size, dtype=np.float64)
    plane_x = (2 * (texel + 0.5) / size - 1) * face["tanHalfX"]
    # Image rows are top-down; the face's v axis points up.
    plane_y = (1 - 2 * (texel + 0.5) / size) * face["tanHalfY"]
    reach = np.sqrt(1.0 + plane_y[:, None] ** 2 + plane_x[None, :] ** 2)
    distance = depth * reach
    return np.where((distance < near) | (distance > far), far, distance)


def resample_faces(images, lookup, linear):
    """Gather the output frame from the rendered source faces.

    ``images`` holds one ``(S, S, ...)`` array per face of the lookup, in its
    order. ``linear`` interpolates colour bilinearly (ClampToEdge, as the
    browser's atlas texture); otherwise the nearest texel is taken, the way
    depth and label ids are read. Pixels without a direction stay 0.
    """
    stack = np.stack([np.asarray(image, dtype=np.float64) for image in images])
    size = stack.shape[1]
    slot = lookup["slot"]
    height, width = slot.shape
    valid = slot >= 0
    out = np.zeros((height, width) + stack.shape[3:], dtype=np.float64)
    if not valid.any():
        return out
    face = slot[valid]
    u = lookup["u"][valid].astype(np.float64)
    v = lookup["v"][valid].astype(np.float64)
    if not linear:
        column = np.minimum((u * size).astype(np.int64), size - 1)
        # v is measured from the bottom edge of the face, image rows from the top.
        row = size - 1 - np.minimum((v * size).astype(np.int64), size - 1)
        out[valid] = stack[face, row, column]
        return out
    px = u * size - 0.5
    py = v * size - 0.5
    x0 = np.floor(px)
    y0 = np.floor(py)
    weight_x = px - x0
    weight_y = py - y0
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    x1 = np.minimum(x0 + 1, size - 1)
    y1 = np.minimum(y0 + 1, size - 1)
    x0 = np.maximum(x0, 0)
    row0 = size - 1 - np.maximum(y0, 0)
    row1 = size - 1 - np.maximum(y1, 0)
    # One weight per gathered pixel, broadcast over the payload channels.
    trailing = (1,) * (stack.ndim - 3)
    wx = weight_x.reshape((-1,) + trailing)
    wy = weight_y.reshape((-1,) + trailing)
    near_edge = stack[face, row0, x0, ...] * (1 - wx) + stack[face, row0, x1, ...] * wx
    far_edge = stack[face, row1, x0, ...] * (1 - wx) + stack[face, row1, x1, ...] * wx
    out[valid] = near_edge * (1 - wy) + far_edge * wy
    return out
