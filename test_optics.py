import cv2
import numpy as np
from dataclasses import replace
from hologram import optics as o
from hologram.scene import Scene, eyes, project


def test_projection_and_holdout():
    e,t = eyes()
    assert t.sum()==313 and (~t).sum()==312
    assert np.all(t.reshape(25,25)[1:,1:]==t.reshape(25,25)[:-1,:-1])
    assert np.all(t[1:]!=t[:-1])
    for delta in ([65,0],[0,65]):
        np.testing.assert_allclose(project([0,0],-30,np.r_[delta,530]),np.array(delta)*30/560)
    points = np.array([[40,0],[42,1],[0,40],[25,0],[57,0]])
    scene = Scene.checker()
    flat,_ = scene.targets(points,e[::40],0,0)
    assert np.all(flat==flat[0]) and not flat[:,-2:].any()
    y,_ = scene.targets(points,e[::40])
    assert np.any(y!=flat)


def test_maps(tmp_path):
    c = np.zeros((120,120,4),np.uint8); c[60,100] = [0,0,128,255]
    d = np.zeros(c.shape[:2],np.uint16); d[60,100]=65535
    normals = np.zeros_like(c[:,:,:3]); normals[:] = [255,128,128]
    for name,image in zip(('color','depth','normal'),(c,d,normals)):
        assert cv2.imwrite(str(tmp_path/(name+'.png')),image)
    s = Scene.load(tmp_path,0)
    y,hit = s.targets(np.array([[40,0],[41,0]]),np.array([[0,0,530]]),near=0)
    np.testing.assert_allclose(y,[[.2126*((128/255+.055)/1.055)**2.4,0]],rtol=1e-6)
    assert hit.tolist()==[[True,False]]
    other = Scene.load(tmp_path,1)
    assert other.light.sum()<s.light.sum() and np.array_equal(s.depth,other.depth)


def test_occlusion_and_holes():
    s = Scene.checker(120)
    s.visible[:] = False
    s.visible[60,[100,102]]=True
    s.depth[60,[100,102]]=[1,0]
    s.light[60,[100,102]]=[.3,1]
    y,h = s.targets(np.array([[40,0],[42,0]]),np.array([[0,0,530]]),near=0)
    np.testing.assert_allclose(y,[[.3,0]])
    assert h.tolist()==[[True,False]]


def test_carrier_and_units():
    m=o.Model()
    assert np.isclose(m.step,.3725)
    for p in [np.array([40.9874,0]),np.array([0,40.9874])]:
        q=o.directions(p,np.array([[0,0,530]]),m,np.zeros((1,6)))[0,0]
        np.testing.assert_allclose(q,[0,-.42715],atol=1e-5)
        assert abs(.556/abs(q[1])/m.pitch-4.07)<.01


def test_binary_single_orders():
    m=o.Model.preview()
    for f in ([.24,0],[0,-.7683],[.24,-.7683]):
        mask=o.synthesize(40,np.array([f]),np.ones(1),m,np.random.default_rng(7))
        freq=np.array([[f,np.add(f,[.1,0]),np.add(f,[0,.2]),np.negative(f)]])
        p=o.power(mask,40,freq,m)[0]
        assert p[0]>.09 and p[0]>100*max(p[1:3]) and np.isclose(p[0],p[-1])


def test_curved_replay_against_direct_sum():
    m=replace(o.Model(),bands=1)
    f=np.array([[.18,-.81]])
    mask=o.synthesize(27,f,np.ones(1),m,np.random.default_rng(2))
    s=(np.arange(537)-268)*.3725
    u=27000*np.sin(s/27000)
    v=(np.arange(144)[:,None]-72)*.319717+27000*(np.cos(s/27000)-1)
    direct=abs(((mask-mask.mean())*np.exp(-2j*np.pi*(.18*u-.81*v))).mean())**2
    np.testing.assert_allclose(o.power(mask,27,f[None],m),direct,rtol=.003)


def test_fit_and_dark():
    m=o.Model.preview()
    A=np.eye(3)
    assert np.allclose(o.simplex(np.array([2.,1.5,-1.])),[.75,.25,0])
    assert np.allclose(o.fit(A,np.array([.1,.2,.3])),[.1,.2,.3],atol=1e-5)
    w=o.fit(A,np.zeros(3))
    mask=o.synthesize(40,A,w,m,np.random.default_rng(7))
    assert not mask.any() and not o.power(mask,40,np.ones((2,3,2)),m).any()
