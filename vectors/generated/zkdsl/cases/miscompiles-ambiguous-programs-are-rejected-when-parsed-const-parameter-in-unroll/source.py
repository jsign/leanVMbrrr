def f(k: Const):
    for j in unroll(0, 1):
        k = 9
    return k

def main():
    r = f(3)
    return
