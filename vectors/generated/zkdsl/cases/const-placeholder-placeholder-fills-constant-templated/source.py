V = V_PLACEHOLDER

def main():
    a = StackBuf(V)
    a[0] = V
    assert a[0] == 7
    return
