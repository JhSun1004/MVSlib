"""Data-only reader for the single fingerprinted CasMVSNet legacy checkpoint."""

import hashlib
import io
import pickle
import struct
from collections import OrderedDict

import numpy as np
import torch

# The publisher used a pre-1.6 stream. Keep this reader pinned to one artifact.
LEGACY_SHA256 = "ac343e1a6fcec1f6f1cf13a8fd04a9831c0ce09854b73e396dc1d82926eb35dd"
_FLOAT = np.dtype("<f4")
_LONG = np.dtype("<i8")


def _tensor_descriptor(storage, offset, size, stride, requires_grad, hooks):
    return storage,offset,size,stride


class _Metadata(pickle.Unpickler):
    def __init__(self, file, storages):
        super().__init__(file)
        self.storages = storages

    def find_class(self,module,name):
        allowed = {
            ("collections","OrderedDict"):OrderedDict,
            ("torch","FloatStorage"):_FLOAT,
            ("torch","LongStorage"):_LONG,
            ("torch._utils","_rebuild_tensor_v2"):_tensor_descriptor,
        }
        if (module,name) not in allowed:
            raise ValueError(f"Unexpected descriptor {module}.{name}")
        return allowed[module,name]

    def persistent_load(self,item):
        kind,dtype,key,_location,count,view = item
        if kind != "storage" or dtype not in (_FLOAT,_LONG) or view is not None or count < 0:
            raise ValueError("Unexpected legacy storage record")
        previous = self.storages.setdefault(key,(dtype,count))
        if previous != (dtype,count):
            raise ValueError("Conflicting metadata for legacy storage")
        return key


def load_legacy_cascade(data):
    if hashlib.sha256(data).hexdigest() != LEGACY_SHA256:
        raise ValueError("Expected the fingerprinted CasMVSNet release for legacy conversion")
    file = io.BytesIO(data)
    storages = {}
    magic,version,system = (_Metadata(file,storages).load() for _ in range(3))
    if magic != 0x1950A86A20F9469CFC6C or version != 1001 or not system["little_endian"]:
        raise ValueError("Unexpected checkpoint header")
    metadata = _Metadata(file,storages).load()["model"]
    keys = _Metadata(file,storages).load()
    needed = {descriptor[0] for descriptor in metadata.values()}
    arrays = {}
    for key in keys:
        dtype,count = storages[key]
        saved_count, = struct.unpack("<Q",file.read(8))
        if saved_count != count:
            raise ValueError("Unexpected checkpoint storage extent")
        data_bytes = file.read(count*dtype.itemsize)
        if len(data_bytes) != count*dtype.itemsize:
            raise ValueError("Truncated checkpoint storage")
        if key in needed:
            arrays[key] = (dtype,data_bytes)
    if file.read(1) or set(arrays) != needed:
        raise ValueError("Inconsistent legacy storage table")
    result = {}
    for name,(key,offset,shape,stride) in metadata.items():
        dtype,data_bytes = arrays[key]
        array = np.ndarray(
            shape,dtype=dtype,buffer=data_bytes,offset=offset*dtype.itemsize,
            strides=tuple(item*dtype.itemsize for item in stride),
        )
        result[name] = torch.from_numpy(np.array(array,copy=True))
    return result
