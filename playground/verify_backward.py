"""
对拍实验：手写反向传播的六个式子 vs PyTorch 的 backward()
============================================================
目的：证明 .grad 里的数，就是你自己推出来的那些式子算出来的数。
做法：用同一个网络、同一批数据，两边各算一次梯度，然后比差值。

如果最大误差在 1e-7 左右（浮点误差），就说明两者是同一个东西。

运行：python verify_backward.py
"""

import os                            # 【语法】拼路径

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 【语法】避免 OMP 冲突

import torch                         # 【语法】PyTorch
import torch.nn as nn                # 【语法】损失函数在这里

torch.manual_seed(0)                 # 【数学】固定随机种子，两边起点一致

# ---------- 造一个小数据：8 个样本，2 个特征 ----------
m, n_in, n_h = 8, 2, 4               # 【语法】样本数、输入维度、隐藏层宽度
X = torch.randn(m, n_in)             # 【语法】随机输入 (8,2)
Y = (torch.rand(m, 1) > 0.5).float()  # 【语法】随机标签 0 或 1，形状 (8,1)

# ---------- 参数（叶子张量，才能拿到 .grad）----------
W1 = (torch.randn(n_h, n_in) * 0.5).requires_grad_(True)   # 【数学】第 1 层权重 (4,2)
b1 = torch.zeros(n_h, 1).requires_grad_(True)              # 【数学】第 1 层偏置 (4,1)
W2 = (torch.randn(1, n_h) * 0.5).requires_grad_(True)      # 【数学】第 2 层权重 (1,4)
b2 = torch.zeros(1, 1).requires_grad_(True)                # 【数学】第 2 层偏置 (1,1)

# ---------- 前向 ----------
Z1 = X @ W1.t() + b1.view(1, -1)     # 【数学】Z1 = X·W1ᵀ + b1；(8,4)
A1 = torch.relu(Z1)                  # 【数学】ReLU
Z2 = A1 @ W2.t() + b2.view(1, -1)    # 【数学】Z2 = A1·W2ᵀ + b2；(8,1)
loss = nn.BCEWithLogitsLoss()(Z2, Y)  # 【数学】带 sigmoid 的交叉熵，默认对 batch 取平均

# ---------- 路线 A：让 PyTorch 自己算 ----------
loss.backward()                      # 【数学】自动求导，梯度写进 .grad

gW1_auto = W1.grad.clone()            # 【语法】复制一份，免得后面被覆盖
gb1_auto = b1.grad.clone()
gW2_auto = W2.grad.clone()
gb2_auto = b2.grad.clone()

# ---------- 路线 B：手写六个式子 ----------
with torch.no_grad():                 # 【语法】这段只要数值，不需要再求导
    Am2 = torch.sigmoid(Z2)           # 【数学】把 logits 变成概率
    dZ2 = (Am2 - Y) / m               # 【数学】① 输出层误差（loss 是平均，所以自带 1/m）

    dW2 = dZ2.t() @ A1                # 【数学】② dW2 = dZ2ᵀ·A1
    db2 = dZ2.sum(dim=0).view(-1, 1) # 【数学】③ db2 = Σ dZ2；view(-1,1) 让它变成 (1,1) 的列向量

    dA1 = dZ2 @ W2                    # 【数学】④ 把误差传回隐藏层
    dZ1 = dA1 * (Z1 > 0).float()      # 【数学】⑤ 乘 ReLU 的导数

    dW1 = dZ1.t() @ X                 # 【数学】⑥ dW1 = dZ1ᵀ·X
    db1 = dZ1.sum(dim=0).view(-1, 1) # 【数学】db1 = Σ dZ1；注意要变成 (4,1)，和 b1 同形状

# ---------- 比一比 ----------
print("形状检查（两边必须一模一样）：")
print("  W1.grad", tuple(gW1_auto.shape), " 手写 dW1", tuple(dW1.shape))
print("  b1.grad", tuple(gb1_auto.shape), " 手写 db1", tuple(db1.shape))
print("  W2.grad", tuple(gW2_auto.shape), " 手写 dW2", tuple(dW2.shape))
print("  b2.grad", tuple(gb2_auto.shape), " 手写 db2", tuple(db2.shape))

print("\n数值差值（最大绝对误差）：")
print("  dW1 差", (gW1_auto - dW1).abs().max().item())
print("  db1 差", (gb1_auto - db1).abs().max().item())
print("  dW2 差", (gW2_auto - dW2).abs().max().item())
print("  db2 差", (gb2_auto - db2).abs().max().item())

print("\n手写 dW1 的一小块：\n", dW1[:2, :2])
print("autograd 的 W1.grad 同一块：\n", gW1_auto[:2, :2])
