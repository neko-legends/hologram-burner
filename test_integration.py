import numpy as np
from dataclasses import replace
from hologram.scene import eyes
from hologram.optics import Model, directions, quadrature, carriers, dictionary, fit, synthesize, power


def test_finite_disks_and_rotating_axes():
    m = Model.preview()
    p = np.array([40.,0.])
    e,train = eyes(7)
    f,w = quadrature(p,e,m)
    assert np.isclose(w.sum(),1.)
    for model in (replace(m,pupil=0),replace(m,emitter=0)):
        assert not np.allclose(quadrature(p,e,model)[0],f)
    q = directions(p,e,m,np.zeros((1,6)))[:,0].reshape(7,7,2)
    assert np.all(np.diff(q[:,3,0])>0) and np.all(np.diff(q[3,:,1])>0)
    assert np.all(q[3,:,0]==0)
    rotate = np.array([[0.,1.],[-1.,0.]])
    other = e.copy(); other[:,:2] = e[:,:2]@rotate
    np.testing.assert_allclose(q,directions(p@rotate,other,m,np.zeros((1,6)))[:,0].reshape(7,7,2))


def test_replay_is_not_relaxed_prediction():
    m = Model.preview()
    p = np.array([40.,0.])
    e,train = eyes(7)
    f,w = quadrature(p,e,m)
    bank = carriers(p,e[train],m)
    K = dictionary(f,w,bank,m)
    assert K.shape==(49,m.nt*m.nr*m.colors)
    y = K[train,82]
    solution = fit(K[train],y)
    assert np.min(solution)>=0 and solution.sum()<=1+1e-12
    assert np.linalg.norm(K[train]@solution-y)<.1*np.linalg.norm(y)
    mask = synthesize(40,bank,solution,m,np.random.default_rng(42))
    binary = power(mask,40,f[~train],m)@w
    assert binary.max()>0 and not np.allclose(binary,K[~train]@solution)
    np.testing.assert_allclose(binary,power(~mask,40,f[~train],m)@w,atol=1e-13)
