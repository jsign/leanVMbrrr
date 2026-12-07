def main():
    x = hint_witness("x")
    out = StackBuf(2)
    keccak_cells([GEN for GEN in unroll(0, 2)], out)
    return
