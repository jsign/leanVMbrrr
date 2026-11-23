def main():
    ab = StackBuf(2)
    hint_witness(ab, "ab")
    assert ab[0] != ab[1]
    return
