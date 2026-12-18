# Python API

Generated from the docstrings of the installed package. Functions accept NumPy
arrays (and other buffer, `__array__` or CPU DLPack objects) and return new
arrays unless documented otherwise. float32/complex64 inputs are computed in
single precision and float16 inputs are converted to float32; everything
else is computed in double. The exceptions: recursive filters (`sosfilt`,
`lfilter`, the Butterworth helpers, `SosFilter`, `IirFilter`) compute in
float64 also for float32 signals and round only the output; YIN, voice
activity and the adaptive filters compute in float64 only and return
float64; some sums are always accumulated in double. Batch processing along
`axis`, copy rules, `out=`, `workers=` and the dtype table are described in
[Arrays](../guide/arrays.md).

```{eval-rst}
.. autofunction:: mddsp.would_copy
```

## Transforms

```{eval-rst}
.. automodule:: mddsp.transforms
   :members:
```

## Windows, convolution

```{eval-rst}
.. automodule:: mddsp.windows
   :members:
.. automodule:: mddsp.convolution
   :members:
```

## Filters

```{eval-rst}
.. automodule:: mddsp.filter
   :members:
```

## Spectral estimation

```{eval-rst}
.. automodule:: mddsp.spectral
   :members:
```

## Signal generation

```{eval-rst}
.. automodule:: mddsp.generate
   :members:
```

## Audio

```{eval-rst}
.. automodule:: mddsp.audio
   :members:
```

## Adaptive filters

```{eval-rst}
.. automodule:: mddsp.adaptive
   :members:
```

## Processing graph

```{eval-rst}
.. automodule:: mddsp.graph
   :members:
```

## Backends and tuning

```{eval-rst}
.. automodule:: mddsp.backends
   :members:
.. automodule:: mddsp.tuning
   :members:
```

## PyTorch integration (experimental)

Needs the optional `torch` extra (`pip install "mddsp[torch]"`); see
[PyTorch integration](../guide/torch.md). Experimental under the
[API stability policy](../policy/api-stability.md).

```{eval-rst}
.. automodule:: mddsp.torch
   :members:
.. automodule:: mddsp.torch.nn
   :members:
```

See also [Learnable filters](../guide/torch.md#learnable-filters-mddsptorchnn).
