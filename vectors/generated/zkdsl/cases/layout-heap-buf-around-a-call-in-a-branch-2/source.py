def sq(x):
    return x * x

@inline
def arm(v, k: Const, c: Const):
    y = v * GEN ** k
    if const(c == 1):
        y = sq(v)
    return y

def f(a, s):
    t = StackBuf(1)
    t[0] = s
    for i in unroll(0, 2):
        r = match(log(t[0]), range(0, 2), lambda j: arm(a, j, i))
    buf = HeapBuf(2)
    buf[1] = r
    return

def main():
    public = 1
    f(public[1], public[GEN])
    return
