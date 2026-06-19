"""
ParaView Python plugin: density-based point sampler for glyphing.

Importance-samples the points of a dataset so glyph density tracks a chosen
scalar: keep-probability is proportional to the (normalized) value, with a
contrast exponent. All numeric point-data arrays are carried onto the output
so the downstream Glyph filter can color/scale by any variable.

HOW TO LOAD
-----------
1. ParaView -> Tools -> Manage Plugins... -> Load New...
2. Select this file (density_sampler_plugin.py) and load it.
   (Tick "Auto Load" if you want it back on every restart.)
3. Select your .vtu in the pipeline -> Filters -> "Density Sampler".
4. In the Properties panel pick the Scalar from the dropdown, set the knobs,
   Apply. Then add a Glyph filter on the result.

This uses vtk_to_numpy / numpy_to_vtk directly (no dataset_adapter), so every
array is a plain NumPy array with no overloaded operators.
"""

import numpy as np

from paraview.util.vtkAlgorithm import (
    smproxy,
    smproperty,
    smdomain,
    VTKPythonAlgorithmBase,
)
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPointSet, vtkPolyData, vtkCellArray
from vtkmodules.util.numpy_support import (
    vtk_to_numpy,
    numpy_to_vtk,
    numpy_to_vtkIdTypeArray,
)


@smproxy.filter(label="Density Sampler")
@smproperty.input(name="Input", port_index=0)
@smdomain.datatype(dataTypes=["vtkPointSet"], composite_data_supported=False)
class DensitySampler(VTKPythonAlgorithmBase):
    def __init__(self):
        super().__init__(nInputPorts=1, nOutputPorts=1, outputType="vtkPolyData")
        self._value_min = 0.0       # threshold: drop points outside [min, max]
        self._value_max = 1.0
        self._weight_min = 0.0      # density normalization window (contrast)
        self._weight_max = 1.0
        self._fill_threshold = -1.0e30
        self._target_fraction = 0.01
        self._gamma = 2.0
        self._invert = False
        self._seed = 0
        self._array_field = 0       # set by SetInputArrayToProcess (0 = points)
        self._array_name = None

    # --- variable picker: auto-populated dropdown of the input's arrays ---
    @smproperty.xml("""
        <StringVectorProperty name="SelectInputScalars"
            label="Scalar"
            command="SetInputArrayToProcess"
            number_of_elements="5"
            element_types="0 0 0 0 2">
          <ArrayListDomain name="array_list" attribute_type="Scalars">
            <RequiredProperties>
              <Property name="Input" function="Input"/>
            </RequiredProperties>
          </ArrayListDomain>
          <Documentation>Scalar that drives glyph density.</Documentation>
        </StringVectorProperty>""")
    def SetInputArrayToProcess(self, idx, port, connection, field_association, name):
        self._array_field = field_association
        self._array_name = name
        self.Modified()

    @smproperty.doublevector(name="TargetFraction", default_values=[0.01])
    @smdomain.doublerange(min=0.0, max=1.0)
    def SetTargetFraction(self, value):
        self._target_fraction = value
        self.Modified()

    @smproperty.doublevector(name="Gamma", default_values=[2.0])
    @smdomain.doublerange(min=0.0, max=10.0)
    def SetGamma(self, value):
        self._gamma = value
        self.Modified()

    # Threshold range. The ArrayRangeDomain binds it to the selected scalar's
    # range, which is what gives the Properties panel the "reset to data range"
    # button (same mechanism as the Threshold filter).
    @smproperty.doublevector(name="ValueRange", label="Value Range (threshold)",
                             default_values=[0.0, 1.0])
    @smdomain.xml("""
        <ArrayRangeDomain name="value_range">
          <RequiredProperties>
            <Property name="Input" function="Input"/>
            <Property name="SelectInputScalars" function="ArraySelection"/>
          </RequiredProperties>
        </ArrayRangeDomain>""")
    def SetValueRange(self, value_min, value_max):
        self._value_min = value_min
        self._value_max = value_max
        self.Modified()

    # Density normalization window: weight = (value - min) / (max - min),
    # clamped. Independent of the threshold range, so contrast can be tuned
    # over a tighter band than the kept points. Also gets a reset-to-data-range
    # button via its own ArrayRangeDomain.
    @smproperty.doublevector(name="WeightRange", label="Density Normalization Range",
                             default_values=[0.0, 1.0])
    @smdomain.xml("""
        <ArrayRangeDomain name="weight_range">
          <RequiredProperties>
            <Property name="Input" function="Input"/>
            <Property name="SelectInputScalars" function="ArraySelection"/>
          </RequiredProperties>
        </ArrayRangeDomain>""")
    def SetWeightRange(self, weight_min, weight_max):
        self._weight_min = weight_min
        self._weight_max = weight_max
        self.Modified()

    @smproperty.doublevector(name="FillThreshold", default_values=[-1.0e30])
    def SetFillThreshold(self, value):
        self._fill_threshold = value
        self.Modified()

    @smproperty.intvector(name="InvertDensity", default_values=[0])
    @smdomain.xml('<BooleanDomain name="bool"/>')
    def SetInvert(self, value):
        self._invert = bool(value)
        self.Modified()

    @smproperty.intvector(name="Seed", default_values=[0])
    def SetSeed(self, value):
        self._seed = int(value)
        self.Modified()

    def RequestData(self, request, inInfo, outInfo):
        input_dataset = vtkPointSet.GetData(inInfo[0])
        output = vtkPolyData.GetData(outInfo)
        output.Initialize()

        in_pd = input_dataset.GetPointData()
        if not self._array_name:
            raise RuntimeError("No scalar selected -- set 'Scalar' in the panel.")
        scalar_vtk = in_pd.GetArray(self._array_name)
        if scalar_vtk is None:
            raise RuntimeError(
                "Selected scalar '%s' is not a point-data array." % self._array_name)
        scalars = vtk_to_numpy(scalar_vtk)

        valid = ((scalars > self._fill_threshold)
                 & (scalars >= self._value_min)
                 & (scalars <= self._value_max))
        valid_idx = np.flatnonzero(valid)
        chosen = self._importance_sample(scalars, valid_idx)

        all_coords = vtk_to_numpy(input_dataset.GetPoints().GetData())
        coords = np.ascontiguousarray(all_coords[chosen])
        points = vtkPoints()
        points.SetData(numpy_to_vtk(coords, deep=1))
        output.SetPoints(points)

        n_out = chosen.size
        connectivity = np.empty((n_out, 2), dtype=np.int64)
        connectivity[:, 0] = 1
        connectivity[:, 1] = np.arange(n_out)
        verts = vtkCellArray()
        verts.SetCells(n_out, numpy_to_vtkIdTypeArray(connectivity.ravel(), deep=1))
        output.SetVerts(verts)

        out_pd = output.GetPointData()
        for array_index in range(in_pd.GetNumberOfArrays()):
            src = in_pd.GetArray(array_index)
            if src is None:
                continue
            sub = np.ascontiguousarray(vtk_to_numpy(src)[chosen])
            out_arr = numpy_to_vtk(sub, deep=1)
            out_arr.SetName(src.GetName())
            out_pd.AddArray(out_arr)
        if scalar_vtk.GetName():
            out_pd.SetActiveScalars(scalar_vtk.GetName())

        print("valid: %d   kept: %d   (gamma=%g, invert=%s)"
              % (valid_idx.size, n_out, self._gamma, self._invert))
        return 1

    def _importance_sample(self, scalars, valid_idx):
        if valid_idx.size == 0:
            return valid_idx
        values = scalars[valid_idx].astype(np.float64)
        weight_lo, weight_hi = self._weight_min, self._weight_max
        if weight_hi > weight_lo:
            weight = (values - weight_lo) / (weight_hi - weight_lo)
        else:
            weight = np.ones_like(values)
        if self._invert:
            weight = 1.0 - weight
        weight = np.clip(weight, 0.0, 1.0) ** self._gamma

        mean_weight = weight.mean()
        if mean_weight > 0.0:
            keep_probability = np.clip(weight * (self._target_fraction / mean_weight), 0.0, 1.0)
        else:
            keep_probability = np.full_like(weight, self._target_fraction)

        rng = np.random.default_rng(self._seed)
        return valid_idx[rng.random(values.size) < keep_probability]
