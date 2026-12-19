def main():
    t = StackBuf(13)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], t, cap=t[9:13], state=1)
    return
