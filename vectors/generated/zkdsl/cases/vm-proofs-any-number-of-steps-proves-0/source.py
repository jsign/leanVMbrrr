def main():
    h0 = StackBuf(2)
    h0[0] = 5
    h0[1] = 7
    p = 1
    p[1] = h0[0]
    p[GEN] = h0[1]
    return
