def main():
    s = StackBuf(13)
    keccak_cells([0, 0], s, final=0)
    keccak([0, 0], [0, 0], s, state=s)
    return
