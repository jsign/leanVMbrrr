def f(x, c, a, b):
    r = match(log(c), range(0, 2), lambda i: g(x, a, b, i))
    return r

@inline
def g(x, a, b, i: Const):
    if const(i == 0):
        t = a * b
        assert t == x
        y = 0
    else:
        u = a + b
        y = u * u
    return y

def main():
    r = f(GEN ** 2, GEN, GEN ** 3, GEN ** 4)
    return
