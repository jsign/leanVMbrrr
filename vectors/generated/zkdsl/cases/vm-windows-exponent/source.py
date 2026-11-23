def main():
    d = StackBuf(5)
    hint_windows_exponent(d, 4660, 0, 4, 4, 1)
    assert d[1] == GEN ** 4
    assert d[2] == GEN ** 3
    assert d[3] == GEN ** 2
    assert d[4] == GEN ** 1
    return
