@inline
def pack64x2(a, b):
    assert_in_k(a, b)
    return a + 18446744073709551616 * b

def main():
    buff = HeapBuf(6)
    buff[1] = 1
    buff[GEN] = GEN
    for i in mul_range(1, GEN ** 4):
        buff[i * GEN ** 2] = buff[i] * buff[i * GEN]
    h = StackBuf(2)
    h[0] = 5
    h[1] = 7
    d = StackBuf(2)
    keccak(h, h, d)
    packed = pack64x2(5, 7)
    p = 1
    p[1] = buff[GEN ** 4] + packed
    p[GEN] = d[0]
    return
