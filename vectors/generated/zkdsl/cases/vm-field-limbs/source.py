def main():
    l = StackBuf(3)
    v = 340282366920938463463374607431768211456 * 9 + 18446744073709551616 * 7 + 5
    hint_limbs(l, v)
    assert l[0] == 5
    assert l[1] == 7
    assert l[2] == 9
    return
