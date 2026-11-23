def main():
    for i in unroll(0, 1):
        if const(i == 0):
            i = 7
        print(i)
    return
