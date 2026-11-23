def main():
    s = GEN ** 4
    d = StackBuf(4)
    hint_decompose_digits_exponent(d, GEN ** 4660, 16, 4, 4, s)
    x = d[0]
    y = d[1]
    p = 1
    p[1] = x
    p[GEN] = y
    return
