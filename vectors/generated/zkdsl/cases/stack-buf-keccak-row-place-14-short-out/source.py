def main():
    s = StackBuf(4)
    out = StackBuf(3)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out[0:2], x0=s[0:2], x1=[1, 0], val=1, place=14)
    return
