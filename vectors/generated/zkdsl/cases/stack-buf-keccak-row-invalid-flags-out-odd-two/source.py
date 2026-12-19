def main():
    out = StackBuf(13)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, out_odd=1, two=1)
    return
