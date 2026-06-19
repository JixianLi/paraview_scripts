"""
ParaView macro: set the active array's opacity transfer function to a sum of
peaks (one bump per chosen value), so volume rendering / surface opacity
highlights only those values.

INSTALL
-------
Macros -> Import new macro... -> pick this file. It then appears in the Macros
menu and on the Macro toolbar.

USE
---
1. Color the active source by the scalar you care about (or set ARRAY_NAME).
2. Edit the PARAMETERS block below.
3. Run the macro from the Macros menu. The Color Map Editor's opacity curve
   updates live.

WHAT IT DOES
------------
Builds opacity control points tracing a "peak" at each value in PEAK_VALUES and
writes them onto that array's opacity transfer function via
GetOpacityTransferFunction(name).Points. Overlapping peaks are combined by
max (never exceeds PEAK_OPACITY).

Two peak shapes:
  - "linear":   triangular tent. opacity reaches 0 at value +/- WIDTH (where
                WIDTH = WIDTH_FRACTION * data_range). Exactly 3 control points.
  - "gaussian": bell curve with sigma = WIDTH_FRACTION * data_range, sampled
                across +/- 3 sigma. Note the width parameter means half-width
                (linear) vs sigma (gaussian), so a gaussian looks wider than a
                linear peak of the same WIDTH_FRACTION.

NOTE
----
The peak math mirrors scripts/peak_otf_generator.py, inlined here so the macro
is self-contained -- ParaView macros run with __file__ undefined and no reliable
way to import sibling files from this repo.
"""

import numpy as np
from paraview.simple import (
    GetActiveSource,
    GetDisplayProperties,
    GetColorTransferFunction,
    GetOpacityTransferFunction,
    Render,
)

# ============================== PARAMETERS ===============================
ARRAY_NAME = None          # None -> the array currently coloring the active source
KERNEL = "gaussian"        # "gaussian" or "linear"
WIDTH_FRACTION = 0.05      # peak width as a fraction of the scalar data range
PEAK_VALUES = [0.0]        # data values to place opacity peaks at
PEAK_OPACITY = 1.0         # opacity at each peak apex, in [0, 1]
SCALAR_RANGE = None        # None -> use the array's data range; else (low, high)
ENABLE_SURFACE_OPACITY = True   # also turn on opacity mapping for surface reps
# =========================================================================

# Discretization of a gaussian peak (internal; the bell has no compact support).
_GAUSSIAN_HALF_SUPPORT_SIGMAS = 3.0
_GAUSSIAN_SAMPLES_PER_PEAK = 21


def _resolve_array(source):
    """Return (association, name) for the array to edit.

    association is 'POINTS' or 'CELLS'. Uses ARRAY_NAME if set, else the array
    currently coloring the active representation.
    """
    if ARRAY_NAME is not None:
        return _find_association(source, ARRAY_NAME), ARRAY_NAME

    color_array = GetDisplayProperties(source).ColorArrayName
    association, name = color_array[0], color_array[1]
    if not name:
        raise RuntimeError(
            "The active source is not colored by any array. Color it by a "
            "scalar in the Color Map Editor, or set ARRAY_NAME explicitly."
        )
    return _normalize_association(association), name


def _normalize_association(association):
    # ParaView reports 'POINTS'/'CELLS' (newer) or 0/1 (older).
    if association in ("POINTS", "POINT_DATA", 0):
        return "POINTS"
    if association in ("CELLS", "CELL_DATA", 1):
        return "CELLS"
    raise RuntimeError("unexpected field association: %r" % (association,))


def _array_information(source, association, name):
    data_information = source.GetDataInformation()
    if association == "POINTS":
        field = data_information.GetPointDataInformation()
    else:
        field = data_information.GetCellDataInformation()
    return field.GetArrayInformation(name)


def _find_association(source, name):
    for association in ("POINTS", "CELLS"):
        if _array_information(source, association, name) is not None:
            return association
    raise RuntimeError("array '%s' not found in point or cell data." % name)


def _scalar_range(source, association, name):
    if SCALAR_RANGE is not None:
        return float(SCALAR_RANGE[0]), float(SCALAR_RANGE[1])
    info = _array_information(source, association, name)
    if info is None:
        raise RuntimeError("array '%s' not found; cannot read its range." % name)
    low, high = info.GetComponentRange(0)
    return float(low), float(high)


def _build_opacity_points(scalar_range, peak_values, width_fraction, kernel,
                          peak_opacity):
    """Flat ParaView opacity control points [x, opacity, midpoint, sharpness, ...].

    Sampled positions are the data-range endpoints plus per-peak samples, all
    clamped to the range; opacity at each position is the max over peaks.
    """
    low, high = scalar_range
    data_range = high - low
    width = width_fraction * data_range
    if width <= 0.0:
        raise RuntimeError(
            "non-positive peak width (data range = %g, WIDTH_FRACTION = %g)."
            % (data_range, width_fraction)
        )

    positions = [low, high]
    for value in peak_values:
        if kernel == "linear":
            positions += [value - width, value, value + width]
        elif kernel == "gaussian":
            span = _GAUSSIAN_HALF_SUPPORT_SIGMAS * width
            positions += list(np.linspace(value - span, value + span,
                                          _GAUSSIAN_SAMPLES_PER_PEAK))
        else:
            raise RuntimeError("KERNEL must be 'linear' or 'gaussian', got %r"
                               % (kernel,))
    positions = np.unique(np.clip(np.asarray(positions, dtype=np.float64),
                                  low, high))

    opacity = np.zeros_like(positions)
    for value in peak_values:
        if kernel == "linear":
            contribution = 1.0 - np.abs(positions - value) / width
        else:
            contribution = np.exp(-0.5 * ((positions - value) / width) ** 2)
        opacity = np.maximum(opacity, peak_opacity * np.clip(contribution, 0.0, 1.0))

    points = []
    for x, o in zip(positions, opacity):
        points.extend([float(x), float(o), 0.5, 0.0])
    return points


def main():
    source = GetActiveSource()
    if source is None:
        raise RuntimeError("No active source. Select one in the pipeline browser.")

    association, name = _resolve_array(source)
    scalar_range = _scalar_range(source, association, name)
    points = _build_opacity_points(scalar_range, PEAK_VALUES, WIDTH_FRACTION,
                                   KERNEL, PEAK_OPACITY)

    GetOpacityTransferFunction(name).Points = points
    if ENABLE_SURFACE_OPACITY:
        # Surface reps ignore the opacity TF unless this is on; volumes always use it.
        GetColorTransferFunction(name).EnableOpacityMapping = 1
    Render()

    print("peak opacity set on '%s' (%s): %d peaks, kernel=%s, range=[%g, %g]"
          % (name, association, len(PEAK_VALUES), KERNEL,
             scalar_range[0], scalar_range[1]))


main()
