def main():
    x = hint_witness("x")
    r = match(log(x), range(0, 2), lambda GEN: GEN)
    return
