"""Repeat binary replay for the central hogel at finer quadrature, without refitting."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
from .optics import Model, power, quadrature


def check(folder):
    m = Model(**json.loads((folder/'run.json').read_text())['model'])
    with np.load(folder/'experiment.npz') as data:
        train = data['train']
        held = ~train
        target = data['target']
        flat = target[train].mean(axis=0)
        print('patch held RMSE, constant per-hogel train mean:',round(float(np.mean((target[held]-flat)**2)**.5),8))
        i = len(flat)//2
        p,mask = data['points'][i],data['masks'][i]
        reference = data['replay'][held,i]
        for name,model in [('repeat',m),('pad+1',replace(m,pad=m.pad+1)),
                           ('half wavelength step',replace(m,waves=m.waves*2-1)),
                           ('double ray pairs',replace(m,rays=m.rays*2))]:
            freq,w = quadrature(p,data['eyes'][held],model)
            y = power(mask,np.linalg.norm(p),freq,model)@w/data['scale'][i]
            print(name,'held RMS change:',round(float(np.mean((y-reference)**2)**.5),8))
            if name=='repeat':
                np.testing.assert_allclose(y,reference,atol=1e-12,rtol=1e-10)


if __name__=='__main__':
    check(Path(sys.argv[1]))
