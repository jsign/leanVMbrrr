def f(a, b):
    v = a * b
    if a == GEN:
        return 0
    assert a + b == v
    return v

def main():
    r = f(GEN ** 2, GEN ** 3)
    return
