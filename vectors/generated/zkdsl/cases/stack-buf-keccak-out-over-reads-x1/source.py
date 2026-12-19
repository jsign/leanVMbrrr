def main():
    t = StackBuf(3)
    keccak_row([0, 0, 0, 0, 0, 0, 0, 0, 0], t[0:2], x1=t[1:3], val=1, two=1)
    return
