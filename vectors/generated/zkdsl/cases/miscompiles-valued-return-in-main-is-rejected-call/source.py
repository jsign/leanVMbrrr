def check(v):
    assert v == 1
    return v

def main():
    x = hint_witness("x")
    return check(x)
