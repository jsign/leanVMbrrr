def main():
    out = StackBuf(13)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], out, odd=1, val=1, state=1)
    return
