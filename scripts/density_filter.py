"""
ParaView Programmable Filter: value-range sampling of points for glyphing.

HOW TO USE
----------
1. Select small_volume_test.vtu in the pipeline.
2. Filters -> Programmable Filter.
3. In the Properties panel set:  Output Data Set Type = vtkPolyData
4. Replace EVERYTHING in the "Script" box with this whole file.
5. Edit the PARAMETERS block below, then Apply.
6. Add a Glyph filter on the result. Color/scale by any carried array.

WHAT IT DOES
------------
Keeps points whose chosen scalar is real (not the MPAS fill value) AND lies in
[value_min, value_max], then randomly keeps `fraction` of those. All numeric
point-data arrays are carried onto the output so glyphs can use any variable.

This version uses vtk_to_numpy / numpy_to_vtk directly (NOT dataset_adapter),
so every array is a plain NumPy array with no overloaded operators.
"""

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray

# ----------------------------- PARAMETERS ---------------------------------
scalar_name = "timeMonthly_avg_ecosysTracers_ALK"
value_min = 0.0           # drop points below this before sampling
fill_threshold = -1.0e30  # scalars <= this are MPAS land/missing -> dropped
target_fraction = 0.01    # AVERAGE fraction of valid points kept
gamma = 2.0               # density contrast: 1 = linear in value,
                          # >1 concentrates glyphs at high values, <1 flattens
invert = False            # True -> dense where value is LOW instead of HIGH
seed = 0
# --------------------------------------------------------------------------

inp = self.GetInputDataObject(0, 0)
in_pd = inp.GetPointData()

scalar_vtk = in_pd.GetArray(scalar_name)
if scalar_vtk is None:
    names = [in_pd.GetArrayName(i) for i in range(in_pd.GetNumberOfArrays())]
    raise RuntimeError("scalar '%s' not found. Available: %s" % (scalar_name, names))
scalars = vtk_to_numpy(scalar_vtk)

valid = (scalars > fill_threshold) & (scalars >= value_min)
valid_idx = np.flatnonzero(valid)

# Density-based (importance) sampling: keep-probability tracks the scalar.
# Normalize value -> [0,1] over the valid range, apply a contrast exponent,
# then keep each point independently with probability proportional to it.
values = scalars[valid_idx].astype(np.float64)
value_lo, value_hi = values.min(), values.max()
if value_hi > value_lo:
    weight = (values - value_lo) / (value_hi - value_lo)
else:
    weight = np.ones_like(values)
if invert:
    weight = 1.0 - weight
weight = np.clip(weight, 0.0, 1.0) ** gamma

mean_weight = weight.mean()
if mean_weight > 0.0:
    keep_probability = np.clip(weight * (target_fraction / mean_weight), 0.0, 1.0)
else:
    keep_probability = np.full_like(weight, target_fraction)

rng = np.random.default_rng(seed)
chosen = valid_idx[rng.random(values.size) < keep_probability]  # already sorted

print("valid: %d   expected ~%d   kept: %d   (gamma=%g, invert=%s)"
      % (valid_idx.size, int(round(keep_probability.sum())), chosen.size, gamma, invert))

out = self.GetOutputDataObject(0)  # vtkPolyData (per the dropdown); None if unset
out.Initialize()

# --- points ---
all_coords = vtk_to_numpy(inp.GetPoints().GetData())
coords = np.ascontiguousarray(all_coords[chosen])
vtk_points = vtk.vtkPoints()
vtk_points.SetData(numpy_to_vtk(coords, deep=1))
out.SetPoints(vtk_points)

# --- one vertex cell per point so the result also renders as points ---
n_out = chosen.size
connectivity = np.empty((n_out, 2), dtype=np.int64)
connectivity[:, 0] = 1                  # 1 point per vertex cell
connectivity[:, 1] = np.arange(n_out)   # the point id
verts = vtk.vtkCellArray()
verts.SetCells(n_out, numpy_to_vtkIdTypeArray(connectivity.ravel(), deep=1))
out.SetVerts(verts)

# --- carry every numeric point-data array (indexed to the chosen points) ---
out_pd = out.GetPointData()
for array_index in range(in_pd.GetNumberOfArrays()):
    src = in_pd.GetArray(array_index)   # None for non-numeric (e.g. string) arrays
    if src is None:
        continue
    arr = vtk_to_numpy(src)             # 1-D, or (n, ncomp) for multi-component
    sub = np.ascontiguousarray(arr[chosen])
    out_arr = numpy_to_vtk(sub, deep=1)
    out_arr.SetName(src.GetName())
    out_pd.AddArray(out_arr)
out_pd.SetActiveScalars(scalar_name)
