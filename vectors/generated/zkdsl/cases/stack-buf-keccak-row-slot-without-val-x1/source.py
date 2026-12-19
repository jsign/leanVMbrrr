def main():
    s = StackBuf(2)
    out = StackBuf(2)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, x1=[0, 0], two=1)
    return
