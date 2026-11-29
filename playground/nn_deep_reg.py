"""
用"最基础的正则化"优化上周的多层网络（第五周作业）
=========================================================
上一版：2-16-16-16-1，训练集 86%，没有任何正则化，也没有验证集。
这一版只加三样东西，都是最基础的：

    ① 训练集 / 验证集 分开        —— 没有验证集，就不知道自己是"真会"还是"背下来了"
    ② L2 正则（权重衰减）         —— 让权重别长太大，曲线别为了迁就个别点而扭曲
    ③ 按验证集保存最好的参数       —— 训练过头了会变差，留下最好的那一版

为了能看出效果，这次故意把数据变少（每类 120 个点），
网络又给得比较大（2-64-64-1），这样它就很容易"背题"——正是正则化要治的病。

运行：python nn_deep_reg.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- 数据
def make_spirals(n_per_class=120, noise=0.15):
    """两条互相缠绕的螺旋，每类 n_per_class 个点。"""
    m = n_per_class
    t = np.linspace(0.2, 1.0, m) * 4 * np.pi
    r = t / (4 * np.pi)

    x0 = r * np.cos(t) + np.random.randn(m) * noise
    y0 = r * np.sin(t) + np.random.randn(m) * noise
    x1 = r * np.cos(t + np.pi) + np.random.randn(m) * noise
    y1 = r * np.sin(t + np.pi) + np.random.randn(m) * noise

    X = np.vstack((np.hstack((x0, x1)), np.hstack((y0, y1))))
    Y = np.hstack((np.zeros(m), np.ones(m))).reshape(1, -1)
    return X, Y


def split_train_val(X, Y, val_ratio=0.5):
    """
    把数据随机打乱，再按比例切开。
    必须先打乱：数据是"前一半是类 0、后一半是类 1"，不打乱直接切，
    验证集里就只有一种类别，测出来的准确率毫无意义。
    """
    total = X.shape[1]
    idx = np.random.permutation(total)      # 0..total-1 的随机排列
    X, Y = X[:, idx], Y[:, idx]

    n_val = int(total * val_ratio)
    X_val, Y_val = X[:, :n_val], Y[:, :n_val]
    X_tr, Y_tr = X[:, n_val:], Y[:, n_val:]
    return X_tr, Y_tr, X_val, Y_val


# ---------------------------------------------------------------- 参数
def init_params(layer_dims):
    params = []
    for l in range(len(layer_dims) - 1):
        n_in, n_out = layer_dims[l], layer_dims[l + 1]
        W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)
        b = np.zeros((n_out, 1))
        params.append({"W": W, "b": b})
    return params


# ---------------------------------------------------------------- 前向
def forward(X, params):
    caches = []
    A = X
    L = len(params)
    for l in range(L):
        A_prev = A
        Z = params[l]["W"] @ A_prev + params[l]["b"]
        if l == L - 1:
            A = 1 / (1 + np.exp(-Z))
        else:
            A = np.maximum(0, Z)
        caches.append((A_prev, Z))
    return A, caches


# ---------------------------------------------------------------- 代价（加了 L2）
def compute_cost(A_last, Y, params, l2_lambda=0.0):
    """
    交叉熵 + L2 惩罚项。

        L2 项 = (l2_lambda / 2m) * Σ(W²)

    意思是：权重越大，代价越大。于是训练时会"顺便"把权重压小。
    权重小 → 每层对输入的改动更温和 → 曲线更平滑 → 不容易迁就个别怪点。

    为什么要除 2m：m 是样本数，和交叉熵用同一个尺度，λ 才好调；2 只是为了让
    求导之后系数变干净（d/dW (W²/2) = W）。
    """
    m = Y.shape[1]
    ce = -np.sum(Y * np.log(A_last + 1e-8) + (1 - Y) * np.log(1 - A_last + 1e-8)) / m

    if l2_lambda > 0:
        sq = 0.0
        for p in params:
            sq += np.sum(p["W"] ** 2)          # 只惩罚 W，不惩罚 b
        ce += l2_lambda / (2 * m) * sq

    return float(np.squeeze(ce))


# ---------------------------------------------------------------- 反向（梯度里加 L2）
def backward(params, caches, Y, l2_lambda=0.0):
    L = len(params)
    m = Y.shape[1]
    grads = [None] * L

    A_prev_last, Z_last = caches[-1]
    A_last = 1 / (1 + np.exp(-Z_last))
    dZ = A_last - Y                            # 交叉熵 + sigmoid 化简后的结果

    grads[L - 1] = {
        "dW": dZ @ A_prev_last.T / m,
        "db": np.sum(dZ, axis=1, keepdims=True) / m,
    }
    dA = params[L - 1]["W"].T @ dZ

    for l in reversed(range(L - 1)):
        A_prev, Z = caches[l]
        dZ = dA * (Z > 0)
        grads[l] = {
            "dW": dZ @ A_prev.T / m,
            "db": np.sum(dZ, axis=1, keepdims=True) / m,
        }
        if l > 0:
            dA = params[l]["W"].T @ dZ

    # 关键的一行：L2 的导数就是 λ/m * W，直接加在 dW 上。
    # 很多框架里叫 weight_decay，就是这个东西。
    if l2_lambda > 0:
        for l in range(L):
            grads[l]["dW"] += l2_lambda / m * params[l]["W"]

    return grads


def update(params, grads, lr):
    for l in range(len(params)):
        params[l]["W"] -= lr * grads[l]["dW"]
        params[l]["b"] -= lr * grads[l]["db"]
    return params


def predict(params, X):
    A_last, _ = forward(X, params)
    return (A_last > 0.5).astype(int)


def accuracy(params, X, Y):
    return float(np.mean(predict(params, X) == Y) * 100)


# ---------------------------------------------------------------- 训练（带验证与早停）
def train(X_tr, Y_tr, X_val, Y_val, layer_dims,
          epochs=8000, lr=0.5, l2_lambda=0.0, print_every=2000):
    """
    和上一版的区别只有三点：
        ① 每一轮都测一次验证集
        ② 记住"验证集最好"的那组参数
        ③ 训练完返回最好那组，而不是最后一轮那组
    """
    params = init_params(layer_dims)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val = float("inf")
    best_params = None
    best_epoch = -1

    for epoch in range(epochs):
        A_last, caches = forward(X_tr, params)
        cost = compute_cost(A_last, Y_tr, params, l2_lambda)
        grads = backward(params, caches, Y_tr, l2_lambda)
        params = update(params, grads, lr)

        # 每一轮都看一次验证集：这才是"真实水平"
        val_A, _ = forward(X_val, params)
        val_cost = compute_cost(val_A, Y_val, params, 0.0)   # 验证只看交叉熵，不算正则项

        hist["train_loss"].append(cost)
        hist["val_loss"].append(val_cost)
        hist["train_acc"].append(accuracy(params, X_tr, Y_tr))
        hist["val_acc"].append(accuracy(params, X_val, Y_val))

        if val_cost < best_val:
            best_val = val_cost
            best_epoch = epoch
            best_params = [{"W": p["W"].copy(), "b": p["b"].copy()} for p in params]

        if epoch % print_every == 0:
            print(f"  epoch {epoch:5d}   train_loss {cost:.4f}   val_loss {val_cost:.4f}")

    return best_params, best_epoch, best_val, hist


# ---------------------------------------------------------------- 主程序
def main():
    np.random.seed(0)
    X, Y = make_spirals()
    X_tr, Y_tr, X_val, Y_val = split_train_val(X, Y)
    print(f"训练集 {X_tr.shape[1]} 个点，验证集 {X_val.shape[1]} 个点")
    print(f"网络结构：2-64-64-1，参数量约 "
          f"{sum(p['W'].size + p['b'].size for p in init_params([2, 64, 64, 1]))}\n")

    dims = [2, 64, 64, 1]
    settings = [
        ("不加正则（λ=0）", 0.0),
        ("轻正则（λ=0.01）", 0.01),
        ("强正则（λ=0.1）", 0.1),
    ]

    results = []
    for name, lam in settings:
        print(f"训练 {name}")
        np.random.seed(0)                       # 每次重新固定种子，保证三组起点一样
        params, best_epoch, best_val, hist = train(
            X_tr, Y_tr, X_val, Y_val, dims, epochs=8000, lr=0.5, l2_lambda=lam
        )
        tr_acc = accuracy(params, X_tr, Y_tr)
        va_acc = accuracy(params, X_val, Y_val)
        print(f"  → 最好的一轮是第 {best_epoch} 轮"
              f"｜训练集 {tr_acc:.1f}%｜验证集 {va_acc:.1f}%\n")
        results.append((name, params, hist, tr_acc, va_acc, best_epoch))

    # ---------------- 画对比图 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for name, params, hist, tr_acc, va_acc, best_epoch in results:
        axes[0].plot(hist["val_loss"], label=f"{name}  val={va_acc:.1f}%")
        axes[1].plot(hist["val_acc"], label=f"{name}  val={va_acc:.1f}%")

    axes[0].set_title("验证集 loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val loss")
    axes[0].legend(fontsize=8)

    axes[1].set_title("验证集准确率")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val acc (%)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "reg_curves.png"), dpi=130)

    # ---------------- 画最后一个（强正则）的决策边界 ----------------
    name, params, hist, tr_acc, va_acc, best_epoch = results[-1]
    xs = np.linspace(-1.3, 1.3, 300)
    xx, yy = np.meshgrid(xs, xs)
    grid = np.vstack((xx.ravel(), yy.ravel()))
    Z = predict(params, grid).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, alpha=0.25, cmap="RdBu")
    plt.scatter(X_tr[0, Y_tr[0] == 0], X_tr[1, Y_tr[0] == 0], s=10, label="train class 0")
    plt.scatter(X_tr[0, Y_tr[0] == 1], X_tr[1, Y_tr[0] == 1], s=10, label="train class 1")
    plt.scatter(X_val[0, Y_val[0] == 0], X_val[1, Y_val[0] == 0], s=26, marker="x",
                label="val class 0")
    plt.scatter(X_val[0, Y_val[0] == 1], X_val[1, Y_val[0] == 1], s=26, marker="x",
                label="val class 1")
    plt.legend(fontsize=8, loc="upper right")
    plt.title(f"{name}：train {tr_acc:.0f}% / val {va_acc:.0f}%")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "reg_boundary.png"), dpi=130)

    print("图片已保存：reg_curves.png, reg_boundary.png")


if __name__ == "__main__":
    main()
