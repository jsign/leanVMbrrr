f = 3

def f(a):
    return a

def main():
    x = hint_witness("x")
    y = f(x)
    assert y == f
    return
