def main():
    bits = StackBuf(8)
    hint_decompose_bits_exponent(bits, GEN ** 37, 8)
    acc = 0
    for i in unroll(0, 8):
        acc += bits[i] * (2 ** i)
    assert acc == 37
    return
