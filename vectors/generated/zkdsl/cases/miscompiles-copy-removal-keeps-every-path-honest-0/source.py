def f(c, y, w, v):
    x = StackBuf(1)
    if c == 0:
        x[0] = 1
    else:
        x[0] = y
    z = x[0] * w
    assert z == v
    return 0

def main():
    r = f(GEN, GEN ** 3, GEN ** 5, GEN ** 8)
    return
