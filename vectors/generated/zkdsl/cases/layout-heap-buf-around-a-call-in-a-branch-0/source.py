def sq(x):
    return x * x

@inline
def arm(v, k: Const, c: Const):
    y = v * GEN ** k
    if const(c == 1):
        y = sq(v)
    return y

def f(a, s):
    if a == 1:
        buf = HeapBuf(2)
        buf[1] = a
        b = sq(a)
    return

def main():
    public = 1
    f(public[1], public[GEN])
    return
