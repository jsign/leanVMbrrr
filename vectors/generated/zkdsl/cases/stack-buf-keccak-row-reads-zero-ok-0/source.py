def main():
    s = StackBuf(2)
    z = StackBuf(4)
    z[0] = 0
    z[1] = 5
    out = StackBuf(2)
    keccak_row([1, 2, 3, 0, z[0], z[1], z[2], z[3], 0], out, x0=s, val=1, place=0)
    return
