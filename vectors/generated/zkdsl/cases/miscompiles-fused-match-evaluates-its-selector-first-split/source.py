@inline
def sel(saved):
    first = HeapBuf(1)
    saved[1] = first
    return GEN

@inline
def arg():
    second = HeapBuf(1)
    return second

def f(p, i: Const):
    return p * GEN ** (10 * i)

def main():
    saved = HeapBuf(1)
    r = match(log(sel(saved)), range(0, 1), lambda i: f(arg(), i), range(1, 2), lambda i: f(arg() * 1, i))
    assert r == saved[1] * GEN ** 11
    return
