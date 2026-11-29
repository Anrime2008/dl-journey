"""
第五周作业：给上周的网络加上"最基础的正则化"
===============================================================
上一周（第四周）交的网络：2-16-16-16-1，训练集 86%，没有验证集，
也不知道自己是"真会"还是"把训练集背下来了"。

这一版只加三样最基础的东西，不碰高级技巧：

    ① 划分训练集 / 验证集   —— 有了它才知道"真实水平"
    ② 早停（保存验证最好的一版）—— 训练到最后往往在背题，不是最好
    ③ L2 正则（权重衰减）    —— 让权重别长太大，曲线别为了迁就个别点而扭曲

里面每一行代码都有注释：标【语法】的是 Python 语法，标【数学】的是在算什么。

运行：
    cd /d D:\dl-journey
    python playground\nn_deep_reg_everyline.py
"""


# =============================================================================
# 第 0 节：Python 语法小抄（20 条，看不懂代码时回来查）
# =============================================================================
#  1. import numpy as np        → 类似 #include，给库起外号
#  2. a = [1, 2, 3]             → 列表，类似 vector
#  3. d = {"W": 1}              → 字典，类似 map，d["W"] 取值
#  4. params[0]["W"]            → 列表里第 1 个字典的 W（下标从 0 开始）
#  5. for i in range(3)         → i = 0,1,2（range(3) 不含 3）
#  6. for l in reversed(...)    → 倒序循环
#  7. def f(a, b=1):            → 定义函数，b 有默认值
#  8. return a, b               → 一次返回两个值
#  9. [None] * 3                → 长度 3、全是 None 的列表
# 10. X.shape                   → 形状元组，例如 (2, 800)
# 11. X.shape[1]                → 第 2 个数（列数＝样本数）
# 12. W @ X                     → 矩阵乘法（不是 *）
# 13. A.T                       → 转置
# 14. np.sum(x, axis=1, keepdims=True)  → 按行求和并保持二维
# 15. (Z > 0)                   → 一堆 True/False，可直接当 1/0 相乘
# 16. p["W"].copy()             → 复制一份，避免后面被改掉
# 17. f"{x:.4f}"                → 保留 4 位小数
# 18. float("inf")              → 正无穷，用来当"目前为止最好的值"的初值
# 19. np.random.permutation(n)  → 0..n-1 的随机排列（打乱用）
# 20. if __name__ == "__main__" → 直接运行本文件时才执行 main()
# =============================================================================


# ---------- 导入库 ----------
import os                      # 【语法】操作系统接口，这里只用它拼路径
import numpy as np             # 【语法】数值库，别名 np
import matplotlib              # 【语法】画图库
matplotlib.use("Agg")          # 【语法】不弹窗，直接存成图片
import matplotlib.pyplot as plt  # 【语法】画图接口，别名 plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]   # 【语法】中文字体
plt.rcParams["axes.unicode_minus"] = False                        # 【语法】负号正常显示

HERE = os.path.dirname(os.path.abspath(__file__))  # 【语法】本文件所在文件夹


# =============================================================================
# 第 1 节：造数据
# =============================================================================
def make_spirals(n_per_class=400, noise=0.10):
    # 【语法】def 定义函数；两个参数都有默认值
    """两条互相缠绕的螺旋，每类 n_per_class 个点。"""
    m = n_per_class                                              # 【语法】起个短名字

    t = np.linspace(0.2, 1.0, m) * 4 * np.pi                     # 【数学】角度：0.2~1.0 的比例 × 4π
    r = t / (4 * np.pi)                                          # 【数学】半径随角度增长，形成螺旋

    x0 = r * np.cos(t) + np.random.randn(m) * noise               # 【数学】第 0 类：极坐标转直角 + 噪声
    y0 = r * np.sin(t) + np.random.randn(m) * noise               # 【数学】第 0 类的 y
    x1 = r * np.cos(t + np.pi) + np.random.randn(m) * noise       # 【数学】第 1 类：角度差 π（半圈）
    y1 = r * np.sin(t + np.pi) + np.random.randn(m) * noise       # 【数学】第 1 类的 y

    X = np.vstack((np.hstack((x0, x1)), np.hstack((y0, y1))))     # 【语法】hstack 左右拼，vstack 上下叠 → (2, 2m)
    Y = np.hstack((np.zeros(m), np.ones(m))).reshape(1, -1)       # 【语法】前 m 个标签 0，后 m 个 1；reshape(1,-1) 变一行
    return X, Y                                                   # 【语法】返回两个数组


def split_train_val(X, Y, val_ratio=0.3):
    """
    随机打乱后按比例切分。
    必须先打乱：数据是"前一半类 0、后一半类 1"，直接切会让验证集只有一类。
    """
    total = X.shape[1]                        # 【语法】shape[1] 是列数＝样本数
    idx = np.random.permutation(total)        # 【数学】生成 0..total-1 的随机顺序
    X = X[:, idx]                             # 【语法】按这个顺序重排所有列（样本）
    Y = Y[:, idx]                             # 【语法】标签也按同样顺序重排

    n_val = int(total * val_ratio)            # 【语法】int() 取整
    X_val = X[:, :n_val]                      # 【语法】前 n_val 列做验证集
    Y_val = Y[:, :n_val]                      # 【语法】对应标签
    X_tr = X[:, n_val:]                       # 【语法】剩下的做训练集
    Y_tr = Y[:, n_val:]                       # 【语法】对应标签
    return X_tr, Y_tr, X_val, Y_val           # 【语法】返回四个数组


# =============================================================================
# 第 2 节：初始化参数
# =============================================================================
def init_params(layer_dims):
    """按 layer_dims（例如 [2,32,32,1]）造出每层的 W、b。"""
    params = []                                        # 【语法】空列表，装每层的字典
    for l in range(len(layer_dims) - 1):               # 【语法】相邻层组成一组参数
        n_in = layer_dims[l]                           # 【语法】这一层的输入个数
        n_out = layer_dims[l + 1]                      # 【语法】这一层的神经元个数
        W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)   # 【数学】He 初始化，控制初值方差
        b = np.zeros((n_out, 1))                       # 【语法】全 0 的列向量
        params.append({"W": W, "b": b})                # 【语法】装进字典再放进列表
    return params                                      # 【语法】返回列表


# =============================================================================
# 第 3 节：前向传播
# =============================================================================
def forward(X, params):
    """Z[l] = W[l]·A[l-1] + b[l]；中间层 ReLU，最后一层 sigmoid。"""
    caches = []                                        # 【语法】存每层的 (A_prev, Z)
    A = X                                              # 【数学】第 0 层激活＝输入
    L = len(params)                                    # 【语法】层数
    for l in range(L):                                 # 【语法】逐层
        A_prev = A                                     # 【数学】记下这一层的输入
        Z = params[l]["W"] @ A_prev + params[l]["b"]   # 【数学】线性部分
        if l == L - 1:                                 # 【语法】判断是否最后一层
            A = 1 / (1 + np.exp(-Z))                   # 【数学】sigmoid → 0~1 概率
        else:
            A = np.maximum(0, Z)                       # 【数学】ReLU
        caches.append((A_prev, Z))                     # 【语法】缓存（元组）
    return A, caches                                   # 【语法】返回输出和缓存


# =============================================================================
# 第 4 节：代价（交叉熵 + L2 惩罚）
# =============================================================================
def compute_cost(A_last, Y, params, l2_lambda=0.0):
    """
    J = 交叉熵 + (λ/2m)·Σ W²

    L2 的意思：权重越大，惩罚越大。训练时会顺便把权重压小，
    曲线就不会为了迁就个别怪点而剧烈扭曲——这是它防过拟合的机制。
    """
    m = Y.shape[1]                                     # 【语法】样本数
    ce = -np.sum(Y * np.log(A_last + 1e-8) +
                 (1 - Y) * np.log(1 - A_last + 1e-8)) / m   # 【数学】交叉熵（+1e-8 防 log 0）
    if l2_lambda > 0:                                  # 【语法】λ>0 才计算惩罚项
        sq = 0.0                                       # 【语法】累加器
        for p in params:                               # 【语法】遍历每层
            sq += np.sum(p["W"] ** 2)                  # 【数学】只惩罚 W，不惩罚 b
        ce += l2_lambda / (2 * m) * sq                 # 【数学】加进总代价；除以 2m 是为了和交叉熵同尺度
    return float(np.squeeze(ce))                       # 【语法】转成普通小数返回


# =============================================================================
# 第 5 节：反向传播（梯度里多一项 λW/m）
# =============================================================================
def backward(params, caches, Y, l2_lambda=0.0):
    L = len(params)                                    # 【语法】层数
    m = Y.shape[1]                                     # 【语法】样本数
    grads = [None] * L                                 # 【语法】占位列表

    A_prev_last, Z_last = caches[-1]                   # 【语法】-1 取最后一个
    A_last = 1 / (1 + np.exp(-Z_last))                 # 【数学】补算最后一层输出
    dZ = A_last - Y                                    # 【数学】输出层误差（交叉熵+sigmoid 化简）
    grads[L - 1] = {"dW": dZ @ A_prev_last.T / m,      # 【数学】dW = dz·Aᵀ/m
                    "db": np.sum(dZ, axis=1, keepdims=True) / m}   # 【数学】db = Σdz/m
    dA = params[L - 1]["W"].T @ dZ                     # 【数学】把误差传回前一层

    for l in reversed(range(L - 1)):                   # 【语法】从倒数第二层往前
        A_prev, Z = caches[l]                          # 【语法】取缓存
        dZ = dA * (Z > 0)                              # 【数学】ReLU 导数：z>0 为 1
        grads[l] = {"dW": dZ @ A_prev.T / m,           # 【数学】dW
                    "db": np.sum(dZ, axis=1, keepdims=True) / m}  # 【数学】db
        if l > 0:                                      # 【语法】第 1 层之前没有层了
            dA = params[l]["W"].T @ dZ                 # 【数学】继续往前传

    if l2_lambda > 0:                                  # 【语法】加正则梯度
        for l in range(L):                             # 【语法】每层都加
            grads[l]["dW"] += l2_lambda / m * params[l]["W"]   # 【数学】d(λW²/2m)/dW = λW/m
    return grads                                       # 【语法】返回梯度


# =============================================================================
# 第 6 节：更新参数
# =============================================================================
def update(params, grads, lr):
    for l in range(len(params)):                       # 【语法】逐层
        params[l]["W"] -= lr * grads[l]["dW"]          # 【数学】W ← W - lr·dW
        params[l]["b"] -= lr * grads[l]["db"]          # 【数学】b ← b - lr·db
    return params                                      # 【语法】返回


def smooth(values, window=101):
    """
    滑动平均：把相邻 window 个数取平均，用来把"毛刺"压掉，看清趋势。
    只是为了画图好看，不影响任何训练结果。
    """
    out = []                                              # 【语法】结果列表
    half = window // 2                                    # 【语法】// 是整除
    for i in range(len(values)):                          # 【语法】逐点
        lo = max(0, i - half)                             # 【语法】左边界，防止越界
        hi = min(len(values), i + half + 1)               # 【语法】右边界
        out.append(float(np.mean(values[lo:hi])))         # 【数学】取平均
    return out                                            # 【语法】返回平滑后的序列


# =============================================================================
# 第 7 节：预测与准确率
# =============================================================================
def predict(params, X):
    A_last, _ = forward(X, params)                     # 【语法】_ 表示丢掉第二个返回值
    return (A_last > 0.5).astype(int)                  # 【数学】概率>0.5 判 1


def accuracy(params, X, Y):
    return float(np.mean(predict(params, X) == Y) * 100)   # 【数学】猜对的比例 ×100


# =============================================================================
# 第 8 节：训练（带验证集 + 早停）
# =============================================================================
def train(X_tr, Y_tr, X_val, Y_val, layer_dims,
          epochs=8000, lr=0.5, l2_lambda=0.0, print_every=2000):
    """
    比上一版多三件事：
        ① 每轮都测验证集（而不是只在最后测）
        ② 记住验证最好那一轮的参数
        ③ 最后同时返回"最后一轮"和"最好一轮"，方便对比——这就是早停
    """
    params = init_params(layer_dims)                        # 【语法】初始化
    hist = {"train_loss": [], "val_loss": []}               # 【语法】字典装两条曲线

    best_val = float("inf")                                 # 【语法】初值设为正无穷，任何数都比它小
    best_params = None                                      # 【语法】还没找到
    best_epoch = -1                                         # 【语法】记录第几轮最好

    for epoch in range(epochs):                             # 【语法】训练 epochs 轮
        A_tr, caches = forward(X_tr, params)                # 【数学】① 前向（训练集）
        cost = compute_cost(A_tr, Y_tr, params, l2_lambda)  # 【数学】② 代价（含 L2）
        grads = backward(params, caches, Y_tr, l2_lambda)   # 【数学】③ 反向（含 L2 梯度）
        params = update(params, grads, lr)                  # 【数学】④ 更新

        A_val, _ = forward(X_val, params)                   # 【数学】用验证集估真实水平
        val_cost = compute_cost(A_val, Y_val, params, 0.0)  # 【数学】验证损失不含 L2（要比的是预测好坏）

        hist["train_loss"].append(cost)                     # 【语法】记下来画图
        hist["val_loss"].append(val_cost)                   # 【语法】同上

        if val_cost < best_val:                             # 【数学】验证损失创新低
            best_val = val_cost                             # 【语法】更新最好值
            best_epoch = epoch                              # 【语法】记录轮次
            best_params = [{"W": p["W"].copy(), "b": p["b"].copy()} for p in params]  # 【语法】深拷贝一份存起来

        if epoch % print_every == 0:                        # 【语法】每 print_every 轮打印一次
            print(f"  epoch {epoch:5d}  train_loss {cost:.4f}  val_loss {val_cost:.4f}")  # 【语法】f-string

    return params, best_params, best_epoch, best_val, hist  # 【语法】返回最后一轮参数、最好参数、轮次、最好值、曲线


# =============================================================================
# 第 9 节：主程序
# =============================================================================
def main():
    np.random.seed(0)                                        # 【语法】固定随机种子，结果可复现
    X, Y = make_spirals()                                    # 【语法】造 800 个点
    X_tr, Y_tr, X_val, Y_val = split_train_val(X, Y)         # 【语法】切成训练/验证
    print(f"训练集 {X_tr.shape[1]} 个点，验证集 {X_val.shape[1]} 个点")

    dims = [2, 32, 32, 1]                                    # 【语法】网络结构：2 进 → 32 → 32 → 1 出
    total_params = sum(p["W"].size + p["b"].size for p in init_params(dims))  # 【语法】数一下参数量
    print(f"网络结构 2-32-32-1，参数量 {total_params}\n")

    # ---------- 实验一：不加正则，对比"最后一轮"和"验证最好的一轮" ----------
    print("【实验一】不加正则（λ=0），看早停能救回多少")
    np.random.seed(0)                                        # 【语法】重新固定种子
    last_p, best_p, best_ep, best_v, hist0 = train(
        X_tr, Y_tr, X_val, Y_val, dims, epochs=8000, lr=0.5, l2_lambda=0.0)   # 【语法】调用训练

    last_tr = accuracy(last_p, X_tr, Y_tr)                   # 【数学】最后一轮：训练集准确率
    last_va = accuracy(last_p, X_val, Y_val)                  # 【数学】最后一轮：验证集准确率
    best_tr = accuracy(best_p, X_tr, Y_tr)                   # 【数学】最好一轮：训练集
    best_va = accuracy(best_p, X_val, Y_val)                 # 【数学】最好一轮：验证集
    print(f"  最后一轮：train {last_tr:.1f}% / val {last_va:.1f}%")
    print(f"  第 {best_ep} 轮（验证最好）：train {best_tr:.1f}% / val {best_va:.1f}%\n")

    # ---------- 实验二：不同强度的 L2 ----------
    print("【实验二】换不同的 λ，看验证损失怎么变")
    results = []
    for lam in [0.003, 0.01, 0.03]:                          # 【语法】遍历三个 λ
        np.random.seed(0)                                    # 【语法】同一起点，才可比
        _, bp, be, bv, hist = train(
            X_tr, Y_tr, X_val, Y_val, dims, epochs=8000, lr=0.5, l2_lambda=lam,
            print_every=10 ** 9)                             # 【语法】10**9 表示几乎不打印
        va = accuracy(bp, X_val, Y_val)                       # 【数学】验证准确率
        print(f"  λ={lam:<5} 最好第 {be:4d} 轮  验证准确率 {va:.1f}%  验证损失 {bv:.4f}")
        results.append((lam, hist["val_loss"], va))

    # ---------- 画图：三条验证损失曲线 ----------
    plt.figure(figsize=(6.5, 4))                             # 【语法】开图
    plt.plot(smooth(hist0["val_loss"]), label="λ=0（无正则）")   # 【语法】画第一条（已平滑）
    for lam, vl, va in results:                              # 【语法】画其余三条
        plt.plot(smooth(vl), label=f"λ={lam}  val={va:.1f}%")   # 【语法】平滑后画
    plt.xlabel("epoch")                                      # 【语法】横轴名
    plt.ylabel("validation loss")                            # 【语法】纵轴名
    plt.legend(fontsize=8)                                   # 【语法】图例
    plt.title("验证集损失：正则化让曲线后期更平")              # 【语法】标题
    plt.tight_layout()                                       # 【语法】自动边距
    plt.savefig(os.path.join(HERE, "reg_val_curves.png"), dpi=130)   # 【语法】存图

    # ---------- 画图：无正则那个网络的决策边界 ----------
    xs = np.linspace(-1.3, 1.3, 300)                          # 【数学】横向取 300 个点
    xx, yy = np.meshgrid(xs, xs)                             # 【语法】生成网格
    grid = np.vstack((xx.ravel(), yy.ravel()))                # 【语法】铺平成 2×90000
    Z = predict(best_p, grid).reshape(xx.shape)               # 【数学】逐点预测再变回网格

    plt.figure(figsize=(6, 5))                               # 【语法】新图
    plt.contourf(xx, yy, Z, alpha=0.25, cmap="RdBu")          # 【语法】填色区域＝模型划分的边界
    plt.scatter(X_tr[0, Y_tr[0] == 0], X_tr[1, Y_tr[0] == 0], s=8, label="train 0")   # 【语法】训练点
    plt.scatter(X_tr[0, Y_tr[0] == 1], X_tr[1, Y_tr[0] == 1], s=8, label="train 1")   # 【语法】训练点
    plt.legend(fontsize=8)                                   # 【语法】图例
    plt.title(f"无正则，验证最好的一轮：train {best_tr:.0f}% / val {best_va:.0f}%")   # 【语法】标题
    plt.tight_layout()                                       # 【语法】边距
    plt.savefig(os.path.join(HERE, "reg_boundary.png"), dpi=130)   # 【语法】存图

    print("\n图片已保存：reg_val_curves.png, reg_boundary.png")


if __name__ == "__main__":                                   # 【语法】直接运行才执行
    main()                                                   # 【语法】调用主程序
