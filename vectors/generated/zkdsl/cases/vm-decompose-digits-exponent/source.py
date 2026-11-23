def main():
    d = StackBuf(4)
    hint_decompose_digits_exponent(d, GEN ** 4660, 16, 4, 4, 0)
    x = d[0]
    y = d[1]
    p = 1
    p[1] = x
    p[GEN] = y
    return
