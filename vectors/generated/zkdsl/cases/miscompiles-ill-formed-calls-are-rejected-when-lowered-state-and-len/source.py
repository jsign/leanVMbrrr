def main():
    s = StackBuf(13)
    keccak_cells([0, 0], s, final=0)
    t = StackBuf(4)
    o = StackBuf(13)
    keccak([0, 0], [0, 0], o, tail=t, state=s, len=64)
    return
