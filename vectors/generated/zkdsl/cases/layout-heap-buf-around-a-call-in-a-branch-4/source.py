def sq(x):
    return x * x

@inline
def arm(v, k: Const, c: Const):
    y = v * GEN ** k
    if const(c == 1):
        y = sq(v)
    return y

def f(a, s):
    d = StackBuf(1)
    hint_decompose_digits_exponent(d, GEN ** 2, 2, 1, 2, 0)
    b = sq(a)
    buf = HeapBuf(d[0])
    buf[1] = b
    return

def main():
    public = 1
    f(public[1], public[GEN])
    return
