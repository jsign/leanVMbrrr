def main():
    s = StackBuf(2)
    out = StackBuf(2)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, x0=s, two=1)
    return
