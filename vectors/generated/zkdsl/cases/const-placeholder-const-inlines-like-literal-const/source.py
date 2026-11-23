N = 5

def main():
    a = StackBuf(N)
    a[0] = N
    a[1] = N + 2
    assert a[0] == 5
    return
