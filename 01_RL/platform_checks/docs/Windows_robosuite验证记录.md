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

## 重新创建局部环境的验收

同一 Windows 主机在新工作目录重新创建虚拟环境后，核心依赖版本保持一致。`pip check` 与 6 项现有单元测试通过；590000 步最好模型、1000000 步最终模型及容量为 200000 的经验池可加载；seed=10043 的完整 1000 步回报与原记录在 1e-5 容差内一致。离屏 RGB 图像和 MuJoCo 原生窗口均验证通过，窗口自动关闭。

此验收未更新网络参数，也未重新开始训练。基础 Python 仍需安装在本机；Windows 虚拟环境不能作为 Linux 虚拟环境使用。结果见 [环境重建报告](../results/environment_rebuild_result.json)。
