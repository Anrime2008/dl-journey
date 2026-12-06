import torch
import numpy as np

def dm01():
    t1 = torch.tensor(10)
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    data = [[1, 2, 3], [4, 5, 6]]
    t2 = torch.tensor(data)
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    data = np.random.randint(0, 10, size=(2, 3))
    t3 = torch.tensor(data, dtype=torch.float)
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)

dm01()      # ← 少了这行，什么都