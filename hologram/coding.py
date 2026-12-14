"""In-memory coding experiments. Conventions are explicit; NOT a BD codec."""
from functools import lru_cache
import numpy as np

POLY = 0x80000011


def advance(value):
    return ((value<<1)&0xffffffff) ^ (POLY if value>>31 else 0)


def edc(data):
    """MSB-first, initial zero, no final XOR; append big-endian remainder."""
    value = 0
    for byte in data:
        value ^= int(byte)<<24
        for _ in range(8):
            value = advance(value)
    return value


def sector(data):
    if len(data)!=2048:
        raise ValueError('Expected one sector')
    return bytes(data)+edc(data).to_bytes(4,'big')


def scramble(data, psn, seed_for_psn, taps):
    """Caller specifies seed derivation and feedback taps. Right shift, LSB out first."""
    state = int(seed_for_psn(psn))
    if not 0<state<65536 or not 0<taps<65536:
        raise ValueError('Expected nonzero 16-bit seed and taps')
    out = bytearray(data)
    for i in range(len(out)):
        for j in range(8):
            out[i] ^= (state&1)<<j
            state = (state>>1) | (((state&taps).bit_count()&1)<<15)
    return bytes(out)


def multiply(a,b):
    p = 0
    while b:
        if b&1:
            p ^= a
        a = (a<<1) ^ (0x11d if a&128 else 0)
        b >>= 1
    return p


MUL = np.array([[multiply(i,j) for j in range(256)] for i in range(256)],np.uint8)
INV = (MUL==1).argmax(axis=1)


def product(a,b):
    return np.bitwise_xor.reduce(MUL[a[:,:,None],b[None,:,:]],axis=1)


def inverse(a):
    n = len(a)
    aug = np.hstack((a,np.eye(n,dtype=np.uint8)))
    for k in range(n):
        candidates = np.flatnonzero(aug[k:,k])
        if not len(candidates):
            raise ValueError('Singular parity submatrix')
        i = k+candidates[0]
        aug[[i,k]] = aug[[k,i]]
        aug[k] = MUL[INV[aug[k,k]],aug[k]]
        factors = aug[:,k].copy(); factors[k]=0
        aug ^= MUL[factors[:,None],aug[k]]
    return aug[:,n:]


def roots(n,first):
    powers = [1]
    for _ in range(254):
        powers.append(multiply(powers[-1],2))
    return [powers[i%255] for i in range(first,first+n)]


@lru_cache(None)
def parity_map(first=0):
    """Systematic shortened RS(248,216), α=2; generate via polynomial division."""
    g = np.ones(1,np.uint8)
    for root in roots(32,first):
        g = np.pad(g,(0,1)) ^ np.pad(MUL[root,g],(1,0))
    work = np.eye(248,216,dtype=np.uint8)
    for i in range(216):
        work[i:i+33] ^= MUL[g[:,None],work[i]]
    return work[216:]


def syndromes(words,first=0):
    """Horner evaluation independent of parity generation."""
    r = np.array(roots(32,first))[:,None]
    acc = np.zeros((32,words.shape[1]),np.uint8)
    for row in words:
        acc = MUL[r,acc]^row
    return acc


@lru_cache(None)
def influences():
    # Linear response of one altered byte at any position of a 2052-byte sector.
    table = np.zeros((2052,256),np.uint32)
    effect = POLY
    for row in table[::-1]:
        for bit in range(8):
            n = 1<<bit
            row[n:2*n] = row[:n]^effect
            effect = advance(effect)
    return table


def residual(data):
    return int.from_bytes(b''.join(edc(s).to_bytes(4,'little') for s in data.reshape(32,2052)),'little')


def solve_bits(columns,target):
    """Incremental GF(2) elimination; Python ints pack all sector syndrome bits."""
    pivots = {}
    solution = 0
    if not target:
        return 0
    for i,col in enumerate(columns):
        combo = 1<<i
        while col:
            p = col.bit_length()-1
            if p not in pivots:
                pivots[p] = (col,combo)
                break
            value,mask = pivots[p]
            col ^= value; combo ^= mask
        while target and (target.bit_length()-1) in pivots:
            value,mask = pivots[target.bit_length()-1]
            target ^= value; solution ^= mask
        if not target:
            return solution
    raise ValueError(f'Insufficient EDC freedom (rank {len(pivots)})')


def compensate(data, desired, stream, first=0):
    """Force all parity bytes and zero EDC residuals. Row-major fixture layout.

    data and stream: scrambled (216,304) and corresponding XOR mask, respectively.
    Returns one systematic matrix, never serializes user data.
    """
    for a,shape in [(data,(216,304)),(stream,(216,304)),(desired,(32,304))]:
        if a.shape!=shape or a.dtype!=np.uint8:
            raise ValueError(f'Expected uint8 {shape}')
    # The EDC polynomial contains x+1. If the RS roots include 1, XOR of
    # each word is zero too. Incompatible global parity cannot be repaired.
    if 1 in roots(32,first) and (int(np.bitwise_xor.reduce(stream.ravel())) ^
                                  int(np.bitwise_xor.reduce(desired.ravel()))).bit_count()%2:
        raise ValueError('Incompatible global parity; relax one requested parity bit')
    G = parity_map(first)
    # One pivot row and one spare row wholly inside each sector.
    J = (np.arange(32)*2052+303)//304
    spare = J+1
    inv = inverse(G[:,J])
    d = data.copy()
    d[J] ^= product(inv,desired^product(G,d))
    # Each free byte change requires a 32-byte compensating column change.
    null = np.vstack((product(inv,G[:,spare]),np.ones(32,np.uint8)))
    def moves():
        for col in range(304):
            for j,row in enumerate(spare):
                indices = np.r_[J,row]
                for bit in range(8):
                    yield indices,col,MUL[1<<bit,null[:,j]]
    def effects():
        table = influences()
        for rows,col,delta in moves():
            offsets = (rows*304+col)%2052
            parts = table[offsets,delta]
            # The last entry belongs to the same sector as the spare row.
            parts[rows[-1]*304//2052] ^= parts[-1]
            yield int.from_bytes(parts[:-1].astype('<u4').tobytes(),'little')
    combo = solve_bits(effects(),residual(d^stream))
    for i,(rows,col,delta) in enumerate(moves()):
        if i>=combo.bit_length():
            break
        if (combo>>i)&1:
            d[rows,col] ^= delta
    words = np.vstack((d,desired))
    if residual(d^stream) or syndromes(words,first).any():
        raise ArithmeticError('Re-encoding failed')
    return words
