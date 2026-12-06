"""
用 PyTorch 写一个简单的 ANN（本周学的是 Tensor 和自动微分）
================================================================
上周是纯 numpy：反向传播的六个公式要自己推、自己写。
这一周学了 Tensor 和 autograd，所以同样的网络可以变成：

    loss.backward()            # 一行，梯度自动算出来
    W -= lr * W.grad           # 自己取出来更新

这个文件分两段，正好对应"手写"和"交给框架"：

    第一段：手写参数 + autograd 自动求导   → 让你看见 .grad 里到底是什么
    第二段：nn.Sequential + optimizer     → 工程里的正常写法

不做正则化（本周不要求）。每行都有注释：
    【语法】Python / PyTorch 用法
    【数学】这行在算什么

运行：python ann_torch_everyline.py
"""


# =============================================================================
# 第 0 节：PyTorch 语法的 12 条小抄
# =============================================================================
#  1. torch.tensor([[1,2],[3,4]])     → 造张量（类似 numpy 数组，但能求导）
#  2. dtype=torch.float32             → 指定数据类型；神经网络默认用 float32
#  3. x.shape                          → 形状，torch.Size([2, 400])
#  4. x[:, 0:5]                        → 切片：所有行的前 5 列
#  5. x[0, :]                          → 第 0 行的所有列
#  6. @                                → 矩阵乘法（同 numpy）
#  7. requires_grad=True               → 告诉 PyTorch"这个要算梯度"
#  8. loss.backward()                  → 从 loss 往回求所有梯度
#  9. W.grad                           → 求完梯度后，梯度存在这里（形状同 W）
# 10. x.detach() / with torch.no_grad()→ 这段不算梯度（更新参数、评估时用）
# 11. nn.Linear(2, 16)                → 一个全连接层，内部自带 W、b
# 12. optimizer.zero_grad()            → 梯度清零（不清会累加）
# =============================================================================


import os                          # 【语法】拼路径用

# Windows + conda 的经典坑：torch 自带 libomp，conda 的 numpy 自带 libiomp5md，
# 两个 OpenMP 同时初始化会报 OMP: Error #15 直接退出。加这行让程序继续跑。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch                       # 【语法】PyTorch 主库
import torch.nn as nn              # 【语法】nn 里是各种"层"和"损失函数"
import numpy as np                 # 【语法】造数据还是用 numpy 方便
import matplotlib                  # 【语法】画图
matplotlib.use("Agg")              # 【语法】不弹窗
import matplotlib.pyplot as plt    # 【语法】画图接口

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]  # 【语法】中文字体
plt.rcParams["axes.unicode_minus"] = False                       # 【语法】负号正常

HERE = os.path.dirname(os.path.abspath(__file__))                # 【语法】本文件目录
torch.manual_seed(0)                                             # 【数学】固定随机种子
np.random.seed(0)                                                # 【数学】同上


# =============================================================================
# 第 1 节：造数据（同心圆），并转成 Tensor
# =============================================================================
def make_circles(n_per_class=300):
    """
    内圈（半径 0~1）是类别 0，外圈（半径 1.2~2.2）是类别 1。
    这类数据一条直线分不开，但一个隐藏层就够了。
    """
    m = n_per_class                                             # 【语法】每类多少个点

    ang0 = np.random.rand(m) * 2 * np.pi                        # 【数学】内圈：随机角度
    r0 = np.random.rand(m) * 1.0                                # 【数学】内圈：半径 0~1
    ang1 = np.random.rand(m) * 2 * np.pi                        # 【数学】外圈：随机角度
    r1 = 1.2 + np.random.rand(m) * 1.0                          # 【数学】外圈：半径 1.2~2.2

    x0 = np.stack([r0 * np.cos(ang0), r0 * np.sin(ang0)], axis=1)   # 【语法】stack 把两列拼成 (m,2)
    x1 = np.stack([r1 * np.cos(ang1), r1 * np.sin(ang1)], axis=1)   # 【语法】同上

    X = np.concatenate([x0, x1], axis=0)                        # 【语法】上下拼成 (2m, 2)
    Y = np.concatenate([np.zeros(m), np.ones(m)])               # 【语法】标签：前 m 个 0，后 m 个 1

    # 转成张量。注意 dtype：PyTorch 默认 float32，不指定也行，但写出来更清楚
    X = torch.tensor(X, dtype=torch.float32)                    # 【语法】numpy → tensor
    Y = torch.tensor(Y, dtype=torch.float32).view(-1, 1)         # 【语法】view(-1,1) 变成 (2m,1) 的列向量
    return X, Y                                                 # 【语法】返回两个张量


def split_data(X, Y, val_ratio=0.3):
    """打乱后切训练/验证。torch.randperm 相当于 numpy 的 permutation。"""
    n = X.shape[0]                                              # 【语法】shape[0] 是行数（样本数）
    idx = torch.randperm(n)                                     # 【语法】0..n-1 的随机排列
    X, Y = X[idx], Y[idx]                                       # 【语法】用索引重排（这就是你学的"索引"）
    n_val = int(n * val_ratio)                                  # 【语法】验证集取 30%
    return X[n_val:], Y[n_val:], X[:n_val], Y[:n_val]           # 【语法】切片：后面训练，前面验证


# =============================================================================
# 第 2 节：先看看 Tensor 的建立、形状、索引（本周的重点之一）
# =============================================================================
def show_tensor_basics(X, Y):
    print("=== Tensor 基础 ===")
    print("X 的形状:", X.shape, " 类型:", X.dtype)                # 【语法】打印形状和类型
    print("Y 的形状:", Y.shape)
    print("第 1 个样本的两个特征:", X[0, :].tolist())              # 【语法】第 0 行全部列
    print("前 5 个样本第 1 个特征:", X[:5, 0].tolist())            # 【语法】前 5 行、第 0 列
    print("前 5 个标签:", Y[:5, 0].tolist())                       # 【语法】切片取前 5 个

    # 造几个张量，看看它和 numpy 的关系
    a = torch.zeros(2, 3)                                          # 【语法】2×3 全 0
    b = torch.ones(2, 3)                                           # 【语法】全 1
    c = torch.randn(2, 3)                                          # 【语法】标准正态随机
    print("zeros:", a.shape, " ones:", b.shape, " randn:", c.shape)
    print("加法:", (a + b)[0].tolist())                            # 【语法】逐元素加
    print()

    # 关键区别：tensor 默认不需要梯度，要显式打开
    w = torch.randn(3, 1, requires_grad=True)                      # 【语法】打开求导开关
    print("w.requires_grad =", w.requires_grad)                     # 【语法】True 表示会被求导
    print()


# =============================================================================
# 第 3 节：版本一 —— 手写参数 + autograd
# =============================================================================
def train_manual(X_tr, Y_tr, X_val, Y_val, epochs=2000, lr=0.5):
    """
    参数自己建，但梯度交给 autograd。
    对比一下：上周要手写 6 行反向公式，这里只要 loss.backward()。
    """
    n_in = X_tr.shape[1]                                        # 【数学】输入维度 = 2
    n_h = 16                                                    # 【语法】隐藏层宽度（超参数）
    n_out = 1                                                   # 【数学】输出 1 个（二分类）

    # 注意一个坑：不能写成 torch.randn(..., requires_grad=True) * 0.1，
    # 那样乘完之后得到的是"非叶子张量"，.grad 永远是 None。
    # 正确做法：先算好值，再用 .requires_grad_(True) 打开求导开关。
    W1 = (torch.randn(n_h, n_in) * 0.1).requires_grad_(True)      # 【数学】小随机数初始化并打开求导
    b1 = torch.zeros(n_h, 1).requires_grad_(True)                 # 【数学】偏置初始化为 0
    W2 = (torch.randn(n_out, n_h) * 0.1).requires_grad_(True)     # 【数学】第二层权重
    b2 = torch.zeros(n_out, 1).requires_grad_(True)               # 【数学】第二层偏置

    loss_fn = nn.BCEWithLogitsLoss()                             # 【数学】带 sigmoid 的交叉熵（数值更稳）

    for epoch in range(epochs):                                  # 【语法】训练循环
        # ---- 前向（这里全是普通张量运算，X_tr 是 (560,2)）----
        Z1 = X_tr @ W1.t() + b1.view(1, -1)                      # 【数学】Z1 = X·W1ᵀ + b1；.t() 是转置
        A1 = torch.relu(Z1)                                      # 【数学】ReLU 激活
        Z2 = A1 @ W2.t() + b2.view(1, -1)                        # 【数学】输出层（还没过 sigmoid）
        loss = loss_fn(Z2, Y_tr)                                 # 【数学】算损失

        # ---- 反向：一行搞定 ----
        loss.backward()                                          # 【数学】自动求所有梯度，结果存在 .grad 里
        if epoch == 0:
            first_grad = W1.grad.clone()                          # 【语法】先复制一份，因为下面要清零

        # ---- 更新：要关掉梯度记录，否则更新动作也会被记进计算图 ----
        with torch.no_grad():                                    # 【语法】这段不记录梯度
            W1 -= lr * W1.grad                                   # 【数学】W -= lr * dW
            b1 -= lr * b1.grad                                   # 【数学】b -= lr * db
            W2 -= lr * W2.grad                                   # 【数学】同上
            b2 -= lr * b2.grad                                   # 【数学】同上

        # ---- 手动清零（很重要：不清零梯度会累加）----
        W1.grad.zero_()                                          # 【语法】zero_() 原地清零
        b1.grad.zero_()                                          # 【语法】同上
        W2.grad.zero_()                                          # 【语法】同上
        b2.grad.zero_()                                          # 【语法】同上

        if epoch == 0:
            print("第一次 backward 后，W1.grad 的形状:", first_grad.shape)  # 【语法】和 W1 同形状
            print("W1.grad 的一小块:\n", first_grad[:2, :2])
            print("（这就是上周我们手推的那 6 个公式，现在框架替我们算了）\n")

    # ---- 用训练好的参数做预测 ----
    with torch.no_grad():                                        # 【语法】评估不需要梯度
        Z1 = X_tr @ W1.t() + b1.view(1, -1)
        A1 = torch.relu(Z1)
        Z2 = A1 @ W2.t() + b2.view(1, -1)
        pred_tr = (torch.sigmoid(Z2) > 0.5).float()               # 【数学】概率 > 0.5 判 1

        Z1v = X_val @ W1.t() + b1.view(1, -1)
        A1v = torch.relu(Z1v)
        Z2v = A1v @ W2.t() + b2.view(1, -1)
        pred_val = (torch.sigmoid(Z2v) > 0.5).float()             # 【数学】验证集预测

    acc_tr = (pred_tr == Y_tr).float().mean().item() * 100        # 【数学】猜对的比例
    acc_val = (pred_val == Y_val).float().mean().item() * 100     # 【数学】同上
    print(f"[手写参数 + autograd] 训练集 {acc_tr:.1f}%  验证集 {acc_val:.1f}%\n")
    return acc_tr, acc_val


# =============================================================================
# 第 4 节：版本二 —— 用 nn.Sequential，工程里的正常写法
# =============================================================================
class SimpleANN(nn.Module):
    """
    nn.Module 是 PyTorch 里所有网络的父类。
    继承它、在 __init__ 里定义层、在 forward 里写数据怎么流动，三步。
    """

    def __init__(self, n_in=2, n_h=16, n_out=1):
        super().__init__()                                       # 【语法】调用父类的初始化（固定写法）
        self.net = nn.Sequential(                                # 【语法】按顺序把层摞起来
            nn.Linear(n_in, n_h),                                # 【语法】全连接层：内部自动有 W、b
            nn.ReLU(),                                           # 【语法】激活函数
            nn.Linear(n_h, n_out),                               # 【语法】输出层
        )

    def forward(self, x):                                        # 【语法】定义前向：数据怎么走
        return self.net(x)                                       # 【语法】依次过每一层，输出 logits


def train_module(X_tr, Y_tr, X_val, Y_val, epochs=2000, lr=0.05):
    """标准套路：建模型 → 选损失 → 选优化器 → 循环 前向/损失/反向/更新。"""
    model = SimpleANN()                                          # 【语法】实例化网络
    loss_fn = nn.BCEWithLogitsLoss()                             # 【数学】二分类 + sigmoid 的损失
    opt = torch.optim.SGD(model.parameters(), lr=lr)             # 【数学】随机梯度下降，管理所有参数

    history = []                                                 # 【语法】记录损失，后面画图

    for epoch in range(epochs):                                  # 【语法】训练循环
        model.train()                                            # 【语法】切到训练模式（有 BN/Dropout 时才重要）
        logits = model(X_tr)                                     # 【数学】前向，得到 (560,1)
        loss = loss_fn(logits, Y_tr)                             # 【数学】算损失

        opt.zero_grad()                                          # 【语法】清空上一轮的梯度
        loss.backward()                                          # 【数学】反向求梯度
        opt.step()                                               # 【数学】按梯度更新所有参数

        history.append(loss.item())                              # 【语法】.item() 取出一个 Python 数

        if epoch % 400 == 0:                                     # 【语法】每 400 轮打印一次
            print(f"  epoch {epoch:4d}  loss {loss.item():.4f}")

    # ---- 评估 ----
    model.eval()                                                 # 【语法】切到评估模式
    with torch.no_grad():                                        # 【语法】不算梯度，省内存
        logits_tr = model(X_tr)
        logits_val = model(X_val)
        acc_tr = ((torch.sigmoid(logits_tr) > 0.5).float() == Y_tr).float().mean().item() * 100
        acc_val = ((torch.sigmoid(logits_val) > 0.5).float() == Y_val).float().mean().item() * 100

    print(f"[nn.Sequential + optimizer] 训练集 {acc_tr:.1f}%  验证集 {acc_val:.1f}%\n")
    return model, history, acc_tr, acc_val


# =============================================================================
# 第 5 节：画图（损失曲线 + 决策边界）
# =============================================================================
def plot_all(model, history, X_tr, Y_tr):
    # ---- 图 1：损失曲线 ----
    plt.figure(figsize=(6, 4))                                   # 【语法】开图
    plt.plot(history)                                            # 【语法】直接画一列数
    plt.xlabel("epoch")                                          # 【语法】横轴
    plt.ylabel("loss")                                           # 【语法】纵轴
    plt.title("训练损失")                                         # 【语法】标题
    plt.tight_layout()                                           # 【语法】边距
    plt.savefig(os.path.join(HERE, "ann_loss.png"), dpi=130)     # 【语法】存图

    # ---- 图 2：决策边界 ----
    xs = torch.linspace(-2.5, 2.5, 300)                          # 【语法】横向 300 个点
    grid_x, grid_y = torch.meshgrid(xs, xs, indexing="ij")       # 【语法】生成网格
    pts = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)   # 【语法】拼成 (90000, 2)

    with torch.no_grad():                                        # 【语法】不算梯度
        logits = model(pts)                                      # 【数学】对 9 万个点预测
        prob = torch.sigmoid(logits).view(300, 300)              # 【数学】变回 300×300

    plt.figure(figsize=(6, 5))                                   # 【语法】新图
    plt.contourf(grid_x.numpy(), grid_y.numpy(), prob.numpy(),
                 levels=20, alpha=0.25, cmap="RdBu")              # 【语法】画概率云
    mask0 = (Y_tr[:, 0] == 0).numpy()                             # 【语法】转 numpy 方便画散点
    mask1 = (Y_tr[:, 0] == 1).numpy()
    plt.scatter(X_tr[mask0, 0], X_tr[mask0, 1], s=8, label="train class 0")   # 【语法】画类别 0
    plt.scatter(X_tr[mask1, 0], X_tr[mask1, 1], s=8, label="train class 1")   # 【语法】画类别 1
    plt.legend(fontsize=8)                                       # 【语法】图例
    plt.title("ANN 的决策边界")                                   # 【语法】标题
    plt.tight_layout()                                           # 【语法】边距
    plt.savefig(os.path.join(HERE, "ann_boundary.png"), dpi=130)  # 【语法】存图
    print("图片已保存：ann_loss.png, ann_boundary.png")


# =============================================================================
# 第 6 节：主程序
# =============================================================================
def main():
    X, Y = make_circles()                                        # 【语法】造数据
    X_tr, Y_tr, X_val, Y_val = split_data(X, Y)                  # 【语法】切分
    print(f"训练 {X_tr.shape[0]} 条，验证 {X_val.shape[0]} 条\n")

    show_tensor_basics(X, Y)                                     # 【语法】演示 Tensor 基础

    print("=== 版本一：手写参数 + autograd ===")
    train_manual(X_tr, Y_tr, X_val, Y_val)                       # 【语法】调用

    print("=== 版本二：nn.Sequential + optimizer ===")
    model, history, acc_tr, acc_val = train_module(X_tr, Y_tr, X_val, Y_val)

    plot_all(model, history, X_tr, Y_tr)                         # 【语法】画图


if __name__ == "__main__":                                       # 【语法】直接运行才执行
    main()
