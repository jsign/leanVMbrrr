
from snark_lib import *

Y = 18446744073709551616
Y2 = 340282366920938463463374607431768211456

@inline
def challenge(c0, c1):
    return c0 + Y2 * c1

@inline
def fs_pack(rate, k: Const, x, tag):
    limbs = StackBuf(3)
    hint_limbs(limbs, x)
    assert_in_k(limbs[0], limbs[1])
    assert_in_k(limbs[2], tag)
    rate[2 * k] = limbs[0] + Y * limbs[1]
    rate[2 * k + 1] = limbs[2] + Y * tag
    assert x == rate[2 * k] + Y2 * limbs[2]
    return

def main():
    seed = StackBuf(13)
    keccak_cells([80329770137867282844390613220195990549, 160659540275734565681735197186005627967, 0, 0], seed, final=0)
    rate = StackBuf(2)
    fs_pack(rate, 0, 2381976568446569244354302716464634789893, 1)
    sp = HeapBuf(13)
    keccak(rate[0:2], [0, 0], sp[0:13], state=seed)
    first = challenge(sp[1], sp[GEN])
    nxt = StackBuf(13)
    keccak([0, 0], [0, 0], nxt, state=sp[0:13])
    second = challenge(nxt[0], nxt[1])
    p = GEN ** 0
    p[1] = first
    p[GEN] = second
    return
