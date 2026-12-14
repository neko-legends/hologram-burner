import numpy as np
import pytest
from hologram import coding as c, channel as h


def test_spiral():
    model=h.Spiral()
    assert np.isclose(model.block,71.679132,rtol=1e-12)
    assert np.allclose(model.point(0),[23.98550,0])
    r=model.r0+model.pitch*.001
    np.testing.assert_allclose(model.point(model.length(r)),[r,0],atol=1e-8)
    assert np.isclose(model.length(r),np.pi*(r+model.r0),rtol=1e-9)
    rub,psn,remainder=model.address(r)
    assert rub==2 and psn==0x100040 and 0<=remainder<model.block
    arc=model.source_arcs(0)
    np.testing.assert_allclose(np.diff(arc)[[23,24,69]],[1.5*.0000745,3*.0000745,3*.0000745])
    assert model.source_arcs(495)[-1]<model.block
    b,v=model.envelope([False,True,False],arc[400],0)
    assert v[b==400].item() and not v[0] and not v[-1]


def test_edc_and_scramble():
    x=bytes(range(256))*8
    # Independent binary polynomial long division of the augmented message.
    r=int.from_bytes(x,'big')<<32
    while r.bit_length()>32:
        r^=0x180000011<<(r.bit_length()-33)
    assert c.edc(x)==r and c.edc(c.sector(x))==0
    assert c.edc(c.sector(x)[:-1]+bytes([x[-1]^1]))!=0
    assert c.influences()[0,128]==c.edc(bytes([128])+bytes(2051))
    assert c.scramble(bytes(3),0,lambda psn:1,0x2d)==bytes([1,0,1])


def test_block_compensation_and_interleave():
    rng=np.random.default_rng(888)
    seed=lambda psn:1+(psn%65535)  # arbitrary test fixture, not BD
    def xor(blob,i):
        return c.scramble(blob,0x100000+i,seed,0x2d)
    stream=np.frombuffer(b''.join(xor(bytes(2052),i) for i in range(32)),np.uint8).reshape(216,304)
    data=rng.integers(0,256,(216,304),dtype=np.uint8)
    parity=rng.integers(0,256,(32,304),dtype=np.uint8)
    # Root 1 forces global even parity. Exercise both incompatibility and repair.
    for expected in (1,0):
        odd=(int(np.bitwise_xor.reduce(stream.ravel()))^int(np.bitwise_xor.reduce(parity.ravel()))).bit_count()%2
        parity[0,0]^=odd^expected
        if expected:
            with pytest.raises(ValueError,match='global parity'):
                c.compensate(data,parity,stream)
    words=c.compensate(data,parity,stream)
    assert np.array_equal(words[216:],parity) and not c.syndromes(words).any()
    assert np.sum(data!=words[:216])<=32*(304+6)
    order=rng.permutation(75392).reshape(496,152)
    bis=rng.integers(0,256,(496,3),dtype=np.uint8)
    frame=h.frames(words,order,bis)
    np.testing.assert_array_equal(frame[:,[38,77,116]],bis)
    recovered=h.deframe(frame,order,bis)
    assert np.array_equal(recovered,words)
    for i,chunk in enumerate(recovered[:216].reshape(32,2052)):
        original=xor(chunk.tobytes(),i)
        assert c.sector(original[:2048])==original and c.edc(original)==0
    frame[1,77]^=1
    with pytest.raises(ValueError,match='BIS'):
        h.deframe(frame,order,bis)
    recovered[20,30]^=1
    assert np.any(c.syndromes(recovered))


def test_channel_constraints():
    x=h.insert_dc(np.zeros(1240),np.ones(28))
    assert np.array_equal(np.flatnonzero(x),25+46*np.arange(28))
    t=np.zeros(1902,np.uint8); t[::3]=1
    level,dsv=h.audit(t,4)
    assert abs(dsv).max()==3 and dsv[-1]==0
    np.testing.assert_array_equal(level[:6],[1,1,1,0,0,0])
    t[1]=1
    with pytest.raises(ValueError,match='RLL'):
        h.audit(t,4)
    with pytest.raises(ValueError,match='RMTR'):
        h.audit(np.arange(1902)%2,4)
