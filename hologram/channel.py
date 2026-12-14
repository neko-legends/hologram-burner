"""Section 18–19 coordinate and frame experiments, not a physical format encoder."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Spiral:
    r0: float = 23.98550  # mm
    pitch: float = .319717  # µm / turn
    T: float = .0745  # µm

    @property
    def g(self):
        return self.pitch/(2000*np.pi)

    @property
    def block(self):
        return 962136*self.T/1000

    def length(self,r):
        if np.any(np.asarray(r)<self.r0):
            raise ValueError('Before spiral origin')
        def primitive(x):
            return .5*(x*np.hypot(x,self.g)/self.g+self.g*np.arcsinh(x/self.g))
        return primitive(r)-primitive(self.r0)

    def point(self,s):
        if s<0:
            raise ValueError('Negative arc')
        r = brentq(lambda r:self.length(r)-s,self.r0,self.r0+self.g*s/self.r0+1e-8,xtol=1e-14)
        theta = (r-self.r0)/self.g
        return r*np.array([np.cos(theta),np.sin(theta)])

    def address(self,r):
        s = self.length(r)
        rub = int(np.floor(s/self.block))
        return rub,0x100000+32*rub,s-rub*self.block

    def source_arcs(self,frame):
        if not 0<=frame<496:
            raise ValueError('Invalid frame')
        b = np.arange(1240)
        dc = np.where(b<25,0,1+(b-25)//45)
        return self.T/1000*(2760+1932*frame+30+1.5*(b+dc+.5))

    def envelope(self,mask,center_arc,frame):
        """Map one 5T track strip onto source-bit centers within the same RUB."""
        index = np.floor((self.source_arcs(frame)-center_arc)*1000/(5*self.T)+len(mask)/2).astype(int)
        valid = (index>=0)&(index<len(mask))
        return np.flatnonzero(valid),np.asarray(mask)[index[valid]]


BIS = [38,77,116]
LDC = np.delete(np.arange(155),BIS)


def validate_order(order):
    if order.shape!=(496,152) or not np.array_equal(np.sort(order.ravel()),np.arange(75392)):
        raise ValueError('Supply complete output-to-input LDC permutation')


def frames(words,order,bis):
    validate_order(order)
    if words.shape!=(248,304) or bis.shape!=(496,3) or words.dtype!=np.uint8 or bis.dtype!=np.uint8:
        raise ValueError('Expected uint8 LDC matrix and supplied BIS columns')
    out = np.empty((496,155),np.uint8)
    out[:,LDC] = words.ravel()[order]
    out[:,BIS] = bis
    return out


def deframe(block,order,expected_bis):
    validate_order(order)
    if block.shape!=(496,155) or not np.array_equal(block[:,BIS],expected_bis):
        raise ValueError('Frame or supplied BIS mismatch')
    words = np.empty(75392,np.uint8)
    words[order] = block[:,LDC]
    return words.reshape(248,304)


def bits(values,n):
    x = np.asarray(values)
    if x.shape!=(n,) or not np.isin(x,[0,1]).all():
        raise ValueError(f'Expected {n} bits')
    return x.astype(np.uint8)


DC = np.arange(25,1268,46)


def insert_dc(source,control):
    return np.insert(bits(source,1240),DC-np.arange(28),bits(control,28))


def audit(transitions,max_min_runs,initial=0):
    """Check interior transition intervals only; no adjoining SYNC context."""
    t = bits(transitions,1902)
    runs = np.diff(np.flatnonzero(t))
    if not len(runs) or np.any((runs<2)|(runs>8)):
        raise ValueError('RLL violation or no complete run')
    streak = 0
    for run in runs:
        streak = streak+1 if run==2 else 0
        if streak>max_min_runs:
            raise ValueError('RMTR violation')
    levels = np.bitwise_xor.accumulate(t)^initial
    dsv = (2*levels.astype(int)-1).cumsum()
    return levels,dsv


def select_dc(source,candidates,encode,decode,max_min_runs):
    """Choose among supplied legal 17PP encoder candidates. No assumed mapping tables."""
    best = None
    for control in candidates:
        x = insert_dc(source,control)
        channel = bits(encode(x),1902)
        if int(channel.sum())%2!=int(x.sum())%2 or not np.array_equal(decode(channel),x):
            raise ValueError('Parity or decoded source mismatch')
        levels,dsv = audit(channel,max_min_runs)
        score = (abs(dsv).max(),abs(dsv[-1]))
        if best is None or score<best[0]:
            best = score,control,levels
    if best is None:
        raise ValueError('No DC candidates')
    return best
