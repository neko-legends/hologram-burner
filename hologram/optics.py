"""Scalar first-order inverse model and independent curved-grid binary Fourier replay."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.fft import fft2
from scipy.stats import qmc


@dataclass(frozen=True)
class Model:
    tracks: int = 144  # per independent aperture
    samples: int = 537
    bands: int = 4
    pitch: float = .319717
    T: float = .0745
    nt: int = 21
    nr: int = 5
    colors: int = 7
    waves: int = 31
    rays: int = 16
    pad: int = 4
    height: float = 109.6843
    emitter: float = 3.
    pupil: float = 4.

    @property
    def step(self):
        return 5*self.T

    @classmethod
    def preview(cls):
        return cls(tracks=48,samples=128,bands=2,nt=11,nr=5,colors=3,waves=13,rays=8)


def basis(point):
    x,y = point/np.linalg.norm(point)
    return np.array([[-y,x],[x,y]])  # rows t,r


def directions(point, viewers, model, offsets):
    def unit(a):
        return a[...,:2]/np.linalg.norm(a,axis=-1,keepdims=True)
    p = np.r_[point,0.]
    s = np.array([0.,0.,model.height])-p+offsets[:,:3]
    e = viewers[:,None,:]-p+offsets[:,3:]
    return (unit(s)+unit(e)) @ basis(point).T


def quadrature(point, viewers, m):
    """Paired uniform-area samples in two disks. Return (view,sample,t/r), sample weights."""
    a,b,c,d = qmc.Halton(4,seed=51).random(m.rays).T
    def disk(r,t,diam):
        return np.column_stack((np.cos(2*np.pi*t),np.sin(2*np.pi*t),np.zeros_like(t)))*np.sqrt(r[:,None])*diam/2
    offsets = np.hstack((disk(a,b,m.emitter),disk(c,d,m.pupil)))
    q = directions(point,viewers,m,offsets)
    wave = np.linspace(.4,.7,m.waves)
    weight = np.exp(-.5*((wave-.556)/.045)**2)
    weight[[0,-1]] *= .5
    weight /= weight.sum()*m.rays
    return (q[:,:,None,:]/wave[:,None]).reshape(len(q),-1,2), np.tile(weight,m.rays)


def carriers(point, viewers, m):
    center = np.array([[0.,0.,viewers[0,2]]])
    q = directions(point,np.vstack((center,viewers)),m,np.zeros((1,6)))[:,0]
    a = abs(q[1:]-q[0]).max(0)
    t,r = np.meshgrid(np.linspace(-1,1,m.nt),np.linspace(-1,1,m.nr),indexing='ij')
    return (q[0]+np.stack((t,r),-1)*a)/np.linspace(.4,.7,m.colors)[:,None,None,None]


def kernel(x,n):
    x = x-np.rint(x)
    return (np.sinc(n*x)/np.sinc(x))**2


def dictionary(freq, weights, bank, m):
    # Factor rectangular carrier grid into two Dirichlet kernels before integration.
    out = np.empty((len(freq),len(bank),m.nt,m.nr))
    for k,grid in enumerate(bank):
        for start in range(0,len(freq),32):
            sl = slice(start,start+32)
            response = 0.
            for sign in (-1,1):
                t = kernel((freq[sl,:,0,None]-sign*grid[:,0,0])*m.step,m.samples)
                r = kernel((freq[sl,:,1,None]-sign*grid[0,:,1])*m.pitch,m.tracks)
                response += t.swapaxes(1,2) @ (r*weights[:,None])
            out[sl,k] = response/np.pi**2  # isolated 50% duty square wave order
    return out.reshape(len(freq),-1)


def simplex(x):
    y = x.clip(min=0)
    if y.sum()<=1:
        return y
    s = np.sort(x)[::-1]
    tau = (s.cumsum()-1)/np.arange(1,len(s)+1)
    return (x-tau[s>tau][-1]).clip(min=0)


def fit(K, target, iterations=100):
    """Accelerated constrained least squares with angular residual emphasis."""
    def contrast(x):
        return x+4*(x-x.mean(axis=0))
    A,b = contrast(K),contrast(target)
    w = z = np.zeros(K.shape[1])
    L = np.linalg.norm(K,1)*np.linalg.norm(K,np.inf)*5
    if not L:
        return w
    for i in range(iterations):
        new = simplex(z-K.T@(A@z-b)/L)
        z = new+i/(i+3)*(new-w)
        w = new
    return w


def arc(radius,m):
    s = (np.arange(m.samples)-m.samples//2)*m.step
    r = radius*1000
    return r*np.sin(s/r), -2*r*np.sin(.5*s/r)**2


def synthesize(radius,bank,w,m,rng):
    mask = np.zeros((m.bands,m.tracks,m.samples),bool)
    if not w.any():
        return mask
    u,sag = arc(radius,m)
    v = (np.arange(m.tracks)-m.tracks//2)*m.pitch
    t,r = bank.reshape(-1,2)[w>0].T
    across = np.exp(2j*np.pi*np.outer(v,r))
    along = np.exp(2j*np.pi*(np.outer(t,u)+np.outer(r,sag)))
    for band in mask:
        phases = np.sqrt(w[w>0])*np.exp(2j*np.pi*rng.random(len(t)))
        g = ((across*phases) @ along).real
        band[:] = g > np.sqrt(-np.log(min(1.,w.sum())))*g.std()
    return mask


def power(mask,radius,freq,m):
    """Curved-grid DFT via phase expansion and periodically sampled centered FFTs."""
    u,sag = arc(radius,m)
    shape = (m.pad*m.tracks,m.pad*m.samples)
    t,r = freq[...,0],freq[...,1]
    coords = np.array([r*m.pitch*shape[0], t*m.step*shape[1]])
    # Sag depends only on column. Transform m*sag**k then multiply by (-2πi fr)**k/k!.
    # u-s is tiny but included via a separate first order expansion.
    du = u-(np.arange(m.samples)-m.samples//2)*m.step
    result = np.zeros_like(t)
    for band in mask:
        data = band-band.mean()
        if not data.any():
            continue
        def transform(values):
            padded = np.zeros(shape)
            padded[:m.tracks,:m.samples] = values
            fft = fft2(np.roll(padded,(-m.tracks//2 + m.tracks%2, -(m.samples//2)),axis=(0,1)))
            return map_coordinates(fft,coords,order=3,mode='grid-wrap')/band.size
        amplitude = transform(data)-2j*np.pi*t*transform(data*du)
        factor = 1.
        for k in range(1,9):
            factor = factor*(-2j*np.pi*r/k)
            data = data*sag
            amplitude += factor*transform(data)
        result += abs(amplitude)**2
    return result/len(mask)
