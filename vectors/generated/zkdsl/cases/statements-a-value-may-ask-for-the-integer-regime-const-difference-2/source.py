def main():
    for i in unroll(3, 4):
        v = const(i - 1)
        assert v == 2
    return
