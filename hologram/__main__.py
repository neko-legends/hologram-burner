import argparse
from dataclasses import replace, asdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .scene import Scene, eyes
from .optics import Model, basis, quadrature, carriers, dictionary, fit, synthesize, power


def patch(center, side, model):
    j,i = np.indices((side,side)).reshape(2,-1)-(side-1)/2
    return center + np.column_stack((i*model.samples*model.step,-j*model.bands*model.tracks*model.pitch)) @ basis(center)/1000


def run(args):
    m = Model.preview() if args.preview else Model()
    m = replace(m, **{name:val for name,val in vars(args).items() if name in asdict(m) and val is not None})
    n = args.views or (7 if args.preview else 25)
    if min(n,args.side,m.rays,m.pad)<1 or n<2 or m.waves<2:
        raise ValueError('Invalid sampling dimensions')
    viewers,train = eyes(n,args.field)
    points = patch(np.array(args.center),args.side,m)
    margin = np.hypot(m.samples*m.step,m.bands*m.tracks*m.pitch)/2000
    radius = np.linalg.norm(points,axis=1)
    if not np.all((radius>=args.annulus[0]+margin)&(radius<=args.annulus[1]-margin)):
        raise ValueError('Patch extends beyond selected annulus')
    scene = Scene.load(args.maps,args.shade) if args.maps else Scene.checker()
    target,hit = scene.targets(points,viewers,args.far,args.near,args.annulus)
    solved,replay = np.zeros_like(target),np.zeros_like(target)
    masks,solutions,scales = [],[],[]
    rng = np.random.default_rng(43)
    for i,p in enumerate(points):
        bank = carriers(p,viewers[train],m)
        freq,weights = quadrature(p,viewers,m)
        K = dictionary(freq,weights,bank,m)
        scale = K[train].mean(0).max()
        w = fit(K[train],target[train,i]*scale)
        mask = synthesize(radius[i],bank,w,m,rng)
        solved[:,i] = K@w/scale
        replay[:,i] = power(mask,radius[i],freq,m)@weights/scale
        masks.append(mask); solutions.append(w); scales.append(scale)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'experiment.npz',points=points,eyes=viewers,train=train,coverage=hit,
                        target=target,solved=solved,replay=replay,masks=masks,weights=solutions,scale=scales)
    def tile(a,rows,cols):
        return np.asarray(a).reshape(rows,rows,cols,-1).transpose(0,2,1,3).reshape(rows*cols,-1)
    Image.fromarray(tile(masks,args.side,m.bands*m.tracks)).save(args.out/'mask.png')
    for name,array in [('target',target),('solved',solved),('replay',replay)]:
        image = Image.fromarray(np.uint8(255*tile(array,n,args.side).clip(0,1)))
        image.resize((image.width*12,image.height*12),Image.Resampling.NEAREST).save(args.out/(name+'.png'))
    metrics = {'train':int(train.sum()),'held':int((~train).sum()),'hogels':len(points),'mask_on':int(np.sum(masks))}
    for name,x in [('target',target),('solved',solved),('binary',replay)]:
        metrics[name+'_held_mean'] = round(float(x[~train].mean()),8)
        if name!='target':
            metrics[name+'_held_rmse'] = round(float(np.sqrt(np.mean((x[~train]-target[~train])**2))),8)
    (args.out/'run.json').write_text(json.dumps(dict(options=vars(args),model=asdict(m),metrics=metrics),default=str,indent=2))
    print(json.dumps(metrics))


if __name__=='__main__':
    p = argparse.ArgumentParser(description='NEKO HOLOGRAM | exploratory scalar patch simulation')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--maps',type=Path)
    p.add_argument('--preview',action='store_true',help='lower sampling and smaller apertures')
    p.add_argument('--center',nargs=2,type=float,default=[40.,0.])
    p.add_argument('--field',nargs=2,type=float,default=[8.,8.])
    p.add_argument('--annulus',nargs=2,type=float,default=[26.,56.])
    p.add_argument('--side',type=int,default=3)
    for name in ('views','waves','rays','pad'):
        p.add_argument('--'+name,type=int)
    for name,default in [('far',30.),('near',4.),('shade',.35),('height',109.6843),('emitter',3.),('pupil',4.),('pitch',.319717),('T',.0745)]:
        p.add_argument('--'+name,type=float,default=default)
    run(p.parse_args())
