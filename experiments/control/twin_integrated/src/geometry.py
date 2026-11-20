from run_config import *
import ctypes,subprocess
lib=None
def init():
    global lib
    binary=ROOT/'build/geometry.so'
    if not binary.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(ROOT/'src/geom.cpp'),'-o',str(binary)],check=True)
    lib=ctypes.CDLL(str(binary))
    ptr=lambda dtype:np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
    lib.geometry.argtypes=[ptr('f'),ptr('b'),ctypes.c_int,ptr('f'),ptr('h'),ptr('h')];lib.geometry.restype=None
def geom(s,d):
    if lib is None:init()
    s=np.ascontiguousarray(s.reshape(-1,8,32),'f');d=np.ascontiguousarray(d.reshape(-1,4,8),'b')
    lab=np.zeros((len(s),36),'f');cuts=np.empty((len(s),256),'h');debt=np.empty((len(s),8),'h')
    lib.geometry(s,d,len(s),lab,cuts,debt)
    assert np.all(lab[:,17:21]<=lab[:,21:25]) and np.all(lab[:,25:29]<=lab[:,17:21])
    return lab,cuts,debt
