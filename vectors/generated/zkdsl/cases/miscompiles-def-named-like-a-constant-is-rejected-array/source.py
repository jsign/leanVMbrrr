A = [3]

def A(a):
    return a

def main():
    x = hint_witness("x")
    y = A(x)
    assert y == A[0]
    return
