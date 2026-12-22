"""Zero-list GE host tensor binding from contiguous NumPy buffers."""
import ctypes
import numpy as np
from ge.graph import Tensor, DataType, Format
import ge.graph.tensor as gt


def host_tensor_fast(arr, dtype=np.float32):
    a = np.ascontiguousarray(arr, dtype=dtype)
    if not a.flags.writeable:
        a = a.copy()
    if dtype == np.int32:
        dt = DataType.DT_INT32
        ctype = ctypes.c_int32
    else:
        dt = DataType.DT_FLOAT
        ctype = ctypes.c_float
    shape = list(a.shape)
    dims = (ctypes.c_int64 * len(shape))(*shape) if shape else None
    buf = (ctype * int(a.size)).from_buffer(a)
    t = Tensor.__new__(Tensor)
    t._handle = None
    t._owns_handle = False
    t._owner = None
    t._handle = gt.esb_lib.EsCreateEsCTensor(buf, dims, len(shape), dt, Format.FORMAT_ND)
    if not t._handle:
        raise RuntimeError("EsCreateEsCTensor failed")
    t._owns_handle = True
    return t.to_device()
