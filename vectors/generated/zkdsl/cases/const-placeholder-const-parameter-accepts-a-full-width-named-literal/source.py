def echo(k: Const):
    return k

def main():
    wide = 18446744073709551617
    p = 1
    p[1] = echo(wide)
    return
