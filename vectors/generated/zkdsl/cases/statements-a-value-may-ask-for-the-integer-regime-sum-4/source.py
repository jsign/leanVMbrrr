def main():
    for i in unroll(3, 4):
        v = i + 1
        assert v == 4
    return
