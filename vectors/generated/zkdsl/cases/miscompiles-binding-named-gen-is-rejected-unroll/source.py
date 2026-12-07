def main():
    x = hint_witness("x")
    for GEN in unroll(0, 2):
        assert x != GEN
    return
