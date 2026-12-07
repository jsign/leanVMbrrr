
def run(a, b):
    out = HeapBuf(GEN ** 4)
    for x in mul_range(1, GEN ** 3):
        pair = StackBuf(2)
        pair[0] = x
        pair[1] = (a + b) * x
        p = addr(pair)
        out[x] = p[GEN]
    return out[1]

def main():
    public = 1
    public[1] = run(public[1], public[GEN])
    return
