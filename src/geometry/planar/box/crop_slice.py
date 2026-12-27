# (yslice, xslice) that crop a box out of a NumPy image. A ``type`` statement evaluates its value lazily, which
# Python 3.12 needs, since ``slice`` cannot be subscripted at runtime.
type CropSlice = tuple[slice[int, int, None], slice[int, int, None]]
