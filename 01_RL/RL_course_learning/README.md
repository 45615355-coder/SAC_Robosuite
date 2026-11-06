# 强化学习基础练习

## Monte Carlo 估计圆周率

`monte_carlo_pi.cpp` 在正方形 [-1,1] × [-1,1] 中均匀采样，统计单位圆内样本比例，用 `4 × 圆内样本数 / 总样本数` 估计 π。

使用支持 C++ 的编译器，例如：

```powershell
g++ .\monte_carlo_pi.cpp -O2 -o monte_carlo_pi.exe
.\monte_carlo_pi.exe
```

运行时输入正整数样本量。该练习展示随机采样与 Monte Carlo 估计，不包含强化学习策略。编译产物不纳入版本控制。
