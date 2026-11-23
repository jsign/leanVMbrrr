@inline
def pack64x2(a, b):
    assert_in_k(a, b)
    return a + 18446744073709551616 * b

def main():
    ab = StackBuf(2)
    hint_witness(ab, "ab")
    packed = pack64x2(ab[0], ab[1])
    p = 1
    p[1] = packed
    p[GEN] = packed
    return
