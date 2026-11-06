# Windows 环境验证

## 软件环境

Python 3.11.3，robosuite 1.5.2，MuJoCo 3.9.0，Gymnasium 1.4.0，Stable-Baselines3 2.9.0，PyTorch 2.14.1+cpu。完整版本见 ../requirements-windows.txt。

## 验证结果

| 项目 | 结果 |
|---|---|
| 依赖一致性 | pip check 通过 |
| Panda Lift 创建与交互 | 通过 |
| MuJoCo 原生窗口 | 可启动并执行渲染 |
| SAC 训练 | 256 步、224 次梯度更新 |
| Actor 参数变化和数值检查 | 通过 |
| 模型保存加载 | 同一观测下确定性动作一致 |
| 独立环境评估 | 两轮各 100 步完成 |

详情见 ../results/sac_smoke_result.json。此测试不评价抓取成功率或训练收敛。

## 接口与可选功能

原生 GymWrapper 的观测返回 float64，但声明空间为 float32；验证脚本转换为 float32。额外机器人模型、GR1 全身 IK 和个人 macros 未配置，不影响当前 Panda 默认控制器。GPU、视觉训练与实机接口未验证。

运行命令见本目录上级 README。虚拟环境和本机绝对路径不属于项目数据。
