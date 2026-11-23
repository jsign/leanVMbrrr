def setbuf(b):
    b[1] = GEN * GEN
    return

def main():
    buf = HeapBuf(2)
    n = buf[1]
    setbuf(buf)
    late = HeapBuf(n)
    late[1] = 1
    return
