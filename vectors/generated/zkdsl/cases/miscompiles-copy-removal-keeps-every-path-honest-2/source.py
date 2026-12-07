def f(a, v, c):
    t = a * a
    if c == 0:
        assert t == v
    return 0

def main():
    r = f(GEN, GEN ** 5, GEN)
    return
