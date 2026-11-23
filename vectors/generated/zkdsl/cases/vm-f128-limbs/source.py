def main():
    l = StackBuf(2)
    v = 18446744073709551616 * 7 + 5
    hint_f128_limbs(l, v)
    assert l[0] == 5
    assert l[1] == 7
    return
