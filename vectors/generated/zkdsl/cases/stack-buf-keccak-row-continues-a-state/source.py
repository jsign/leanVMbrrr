def main():
    st = StackBuf(13)
    keccak_row([1, 2, 3, 4, 5, 6, 7, 8, 9], st, state=1, out_odd=1)
    m = StackBuf(9)
    for k in unroll(0, 9):
        m[k] = st[k] + const(k + 10)
    out = StackBuf(2)
    keccak_row([m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]], out, cap=st[9:13], odd=1, two=1)
    p = 1
    p[1] = out[0]
    p[GEN] = out[1]
    return
