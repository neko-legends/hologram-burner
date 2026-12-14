"""Registered orthographic samples in world space, +y up, +z toward eye."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


def eyes(n=25, field=(8, 8), distance=530.):
    j, i = np.indices((n, n)).reshape(2, -1)
    angles = (2 * np.column_stack((i, j)) / (n - 1) - 1) * field
    return distance * np.column_stack((np.tan(np.radians(angles)), np.ones(n*n))), (i+j)%2 == 0


def project(xy, z, eye):
    z = np.asarray(z)[..., None]
    return (eye[2]*np.asarray(xy) - z*eye[:2]) / (eye[2]-z)


def pixels(xy, n):
    return np.floor(xy * [n/120, -n/120] + n/2).astype(int)


@dataclass
class Scene:
    light: np.ndarray
    depth: np.ndarray
    visible: np.ndarray

    @classmethod
    def load(cls, folder, shade=.35):
        def read(name):
            path = Path(folder) / (name+'.png')
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f'Cannot read {path}')
            if image.dtype not in (np.uint8, np.uint16):
                raise ValueError(f'Expected unsigned 8/16 bit {path}')
            return image.astype(np.float32) / np.iinfo(image.dtype).max
        c, d, normals = map(read, ('color','depth','normal'))
        if (d.ndim != 2 or d.shape[0] != d.shape[1] or normals.shape != d.shape+(3,)
                or c.shape not in (d.shape+(3,), d.shape+(4,))):
            raise ValueError('Expected square registered RGB[A], grayscale, RGB maps')
        rgb = c[..., 2::-1]
        alpha = c[...,3] if c.shape[-1]==4 else rgb.any(-1)
        lin = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        normal = 2*normals[...,::-1]-1
        normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True), 1e-8)
        diffuse = np.maximum(0, normal @ np.array([-.36,.48,.8],np.float32))
        y = lin @ np.array([.2126,.7152,.0722],np.float32)
        return cls(y * alpha * (1-shade + shade*diffuse), d, alpha>0)

    @classmethod
    def checker(cls, n=1200):
        x = np.floor(((np.arange(n)+.5)*120/n-60)/2).astype(int)
        y = x[::-1,None]
        return cls(np.where((x+y)%2, .12, 1.), ((x//2+y//2)%3)/2, np.ones((n,n),bool))

    def targets(self, points, viewers, far=30., near=4., annulus=(26,56)):
        """Nearest splat into a cropped z buffer; holes stay black. Returns light and coverage."""
        if not 0 <= near <= far:
            raise ValueError('Expected far >= near >= 0 behind disc')
        n = len(self.depth)
        query = pixels(points,n)
        lo, hi = query.min(0), query.max(0)+1
        w,h = hi-lo
        sample = query-lo
        radius = np.linalg.norm(points,axis=-1)
        valid = (radius>=annulus[0]) & (radius<=annulus[1])
        light = np.zeros((len(viewers),len(points)))
        hit = np.zeros_like(light,bool)
        for k, eye in enumerate(viewers):
            # Invert projected crop corners at both depth extrema to bound source pixels.
            corners = (np.array([lo,hi])-n/2)*[120/n,-120/n]
            bounds = np.vstack([corners+(corners-eye[:2])*a/eye[2] for a in (near,far)])
            b = pixels(bounds,n)
            x,y = np.clip(b.min(0)-1,0,n)
            X,Y = np.clip(b.max(0)+2,0,n)
            j,i = np.nonzero(self.visible[y:Y,x:X]); j+=y; i+=x
            xy = (np.column_stack((i,j))+.5-n/2)*[120/n,-120/n]
            z = -far+(far-near)*self.depth[j,i].astype(float)
            u,v = (pixels(project(xy,z,eye),n)-lo).T
            keep = (u>=0)&(u<w)&(v>=0)&(v<h)
            dest = v[keep]*w + u[keep]
            idx = np.flatnonzero(keep)
            front = np.full(h*w,-np.inf)
            np.maximum.at(front,dest,z[idx])
            winner = z[idx] == front[dest]
            owner = np.full(h*w,-1)
            np.maximum.at(owner,dest[winner],idx[winner])
            src = owner[sample[:,1]*w+sample[:,0]]
            hit[k] = valid & (src>=0)
            take = src[hit[k]]
            light[k,hit[k]] = self.light[j[take],i[take]]
        return light, hit
