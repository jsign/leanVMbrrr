def main():
    h0 = StackBuf(2)
    h0[0] = 5
    h0[1] = 7
    h1 = StackBuf(2)
    keccak(h0, h0, h1)
    p = 1
    p[1] = h1[0]
    p[GEN] = h1[1]
    return
