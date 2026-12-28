"""Run the original MVSNet test graph in a maintained TF v1 compatibility runtime."""

import builtins
from importlib.abc import MetaPathFinder
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_file_location
from io import BytesIO
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import scipy.misc
import tensorflow as tensorflow
import tf_slim
from tensorflow.python.lib.io import file_io

tf=tensorflow.compat.v1
tf.disable_v2_behavior()


def image_transform(images,transforms,interpolation="NEAREST",output_shape=None,name=None):
    images=tf.convert_to_tensor(images)
    transforms=tf.convert_to_tensor(transforms,dtype=tf.float32)
    if images.shape.ndims!=4 or transforms.shape.ndims!=2:
        raise ValueError("Pinned author warp expects NHWC and a batch of transforms")
    shape=tf.shape(images)[1:3] if output_shape is None else output_shape
    return tensorflow.raw_ops.ImageProjectiveTransformV2(
        images=images,transforms=transforms,output_shape=shape,
        interpolation=interpolation.upper(),fill_mode="CONSTANT",name=name,
    )


tf.contrib=SimpleNamespace(
    layers=tf_slim,rnn=SimpleNamespace(RNNCell=tf.nn.rnn_cell.RNNCell),
    image=SimpleNamespace(transform=image_transform),
)
sys.modules["tensorflow"]=tf
builtins.basestring=str
builtins.xrange=range


def imread(stream,mode="RGB"):
    with Image.open(BytesIO(stream.read())) as image:
        return np.asarray(image.convert(mode))


def imsave(stream,image):
    if image.dtype!=np.uint8:
        low,high=float(image.min()),float(image.max())
        scale=255/max(high-low,1)
        image=np.clip((image-low)*scale+.5,0,255).astype(np.uint8)
    buffer=BytesIO()
    Image.fromarray(image).save(buffer,format="JPEG")
    stream.write(buffer.getvalue())


class _BinaryImageIO(file_io.FileIO):
    def __init__(self,name,mode):
        if Path(name).suffix.lower() in (".jpg",".jpeg",".png") and "b" not in mode:
            mode += "b"
        super().__init__(name,mode)


file_io.FileIO=_BinaryImageIO
scipy.misc.imread=imread
scipy.misc.imsave=imsave
script=Path(sys.argv.pop(1)).resolve()


class _Python2Dimensions(SourceFileLoader):
    def get_code(self,fullname):
        source=Path(self.path).read_text()
        if fullname=="cnn_wrapper.network":
            replacements=(("C / group_channel","C // group_channel",2),)
        else:
            replacements=(("FLAGS.max_h / 4","FLAGS.max_h // 4",1),
                          ("FLAGS.max_w / 4","FLAGS.max_w // 4",1))
        for old,new,count in replacements:
            if source.count(old)!=count:
                raise ValueError(f"Unexpected author dimension expression: {old}")
            source=source.replace(old,new)
        return compile(source,self.path,"exec")


class _AuthorFinder(MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        sources={"model":script.parent/"model.py",
                 "cnn_wrapper.network":script.parent.parent/"cnn_wrapper/network.py"}
        if fullname in sources:
            filename=str(sources[fullname])
            loader=_Python2Dimensions(fullname,filename)
            return spec_from_file_location(fullname,filename,loader=loader)
        return None


sys.meta_path.insert(0,_AuthorFinder())
sys.path.insert(0,str(script.parent))
runpy.run_path(str(script),run_name="__main__")
