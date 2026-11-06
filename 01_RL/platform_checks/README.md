# Windows 平台检查

提供 robosuite 与 SAC 的短程兼容性检查，验证环境创建、参数更新、模型保存加载和独立评估。测试模型用于接口检查，不代表学会抓取。

## 内容

- scripts/check_sac.py：256 步 SAC 流程检查。
- requirements-windows.txt：已验证环境的依赖版本快照。
- results/sac_smoke_result.json：测试结果摘要。
- docs/Windows_robosuite验证记录.md：环境与验证说明。

## 运行

在仓库根目录执行：

```powershell
& '.\.venv-robosuite\Scripts\python.exe' -u '.\01_RL\platform_checks\scripts\check_sac.py'
```

模型保存到本目录 models，结果保存到 results。重复运行会覆盖同名验证文件；模型不纳入 Git。
