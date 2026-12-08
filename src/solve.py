"""易拉罐下料的规划问题 —— 混合整数规划求解。

问题：有若干张 1800 cm² 的原料板，要切成罐身和罐盖，每套成品需要 1 个罐身 + 2 个罐盖。
有 4 种切割模式，求在原料板数固定为 Z 时，怎样组合模式使余料面积最小。

用 cvxpy 对 Z = 0..999 逐个求解，结果写入 data.txt 并画两张图。
"""

import cvxpy as cp
from numpy import pi
import matplotlib.pyplot as plt

# 决策变量：4 种切割模式各自使用的原料板数
#   x[0] 模式1:  8 罐身,  0 罐盖, 余料 1800-528π
#   x[1] 模式2:  0 罐身, 50 罐盖, 余料 1800-450π
#   x[2] 模式3:  7 罐身,  6 罐盖, 余料 1800-516π
#   x[3] 模式4:  5 罐身, 18 罐盖, 余料 1800-492π
x = cp.Variable((4,), integer=True)

# y1 = 能配出的完整成品数 = min(罐身总数, 罐盖总数 / 2)
y1 = cp.minimum(
    8 * x[0] + 7 * x[2] + 5 * x[3],
    25 * x[1] + 3 * x[2] + 9 * x[3],
)

# 剩余罐身 / 罐盖
y2 = 8 * x[0] + 7 * x[2] + 5 * x[3] - y1
y3 = 50 * x[1] + 6 * x[2] + 18 * x[3] - 2 * y1

# 目标：总余料面积最小（剩余罐身/罐盖按单件面积折算计入）
S = ((1800 - 528 * pi) * x[0] + (1800 - 450 * pi) * x[1]
     + (1800 - 516 * pi) * x[2] + (1800 - 492 * pi) * x[3]
     + 66 * pi * y2 + 9 * pi * y3)

objective = cp.Minimize(S)

Z_MAX = 1000


def solve_all(z_max=Z_MAX):
    """对 Z = 0 .. z_max-1 逐个求解，返回 (z, 目标值, 各模式用量) 列表。"""
    data = []
    for z in range(z_max):
        constraints = [
            x[0] + x[1] + x[2] + x[3] == z,
            x >= 0,
        ]
        prob = cp.Problem(objective, constraints)
        result = prob.solve()

        if result is None:
            raise RuntimeError(f'Z={z} 求解失败：{prob.status}')
        if isinstance(result, str):
            raise RuntimeError(result)

        usage = [abs(float(v)) for v in x.value]
        data.append((z, float(result), usage))
    return data


def save(data, path='data.txt'):
    with open(path, 'w', encoding='utf-8') as f:
        for z, s, usage in data:
            f.write(f'Z = {z}\n')
            f.write(f'S = {s}\n')
            for i, u in enumerate(usage):
                f.write(f'x[{i + 1}] = {u:.0f}\n')
            f.write('\n')


def plot(data):
    z_values = [d[0] for d in data]
    s_values = [d[1] for d in data]
    usage = [d[2] for d in data]

    plt.figure()
    plt.scatter(s_values, z_values, s=6)
    plt.xlabel('S (总余料面积)')
    plt.ylabel('Z (原料板数)')
    plt.title('余料面积 S 与原料板数 Z 的关系')
    plt.grid(True, alpha=0.3)

    plt.figure()
    plt.plot(z_values, usage, marker='o', markersize=2)
    plt.xlabel('Z (原料板数)')
    plt.ylabel('模式使用次数')
    plt.title('各切割模式的使用次数')
    plt.legend(['模式 1', '模式 2', '模式 3', '模式 4'])
    plt.grid(True, alpha=0.3)

    plt.show()


def main():
    data = solve_all()
    save(data)

    z, s, usage = data[-1]
    print(f'Z = {z} 时，最小余料 S = {s:.2f}')
    for i, u in enumerate(usage):
        print(f'  模式 {i + 1}: {u:.0f} 次')

    plot(data)


if __name__ == '__main__':
    main()
