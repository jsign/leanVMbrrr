def main():
    h0 = StackBuf(2)
    h0[0] = 5
    h0[1] = 7
    h1 = StackBuf(2)
    keccak(h0, h0, h1)
    h2 = StackBuf(2)
    keccak(h1, h1, h2)
    h3 = StackBuf(2)
    keccak(h2, h2, h3)
    p = 1
    p[1] = h3[0]
    p[GEN] = h3[1]
    return
