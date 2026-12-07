def main():
    w = StackBuf(1)
    hint_witness(w, "v")
    out = probe(w[0])
    p = 1
    p[1] = out
    p[GEN] = 1
    return

def probe(v):
    run = StackBuf(2)
    run[0] = v
    run[1] = v * v
    ptr = addr(run)
    keep = HeapBuf(1)
    keep[1] = ptr
    return ptr[GEN]
