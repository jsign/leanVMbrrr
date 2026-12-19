def main():
    out = StackBuf(13)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, state=1, place=0)
    return
