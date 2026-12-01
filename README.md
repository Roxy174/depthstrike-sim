# 愤怒的群友 · DepthStrike

**基于 RGB-D 骨架的三维体感击打游戏**

使用 Orbbec Astra 获取彩色与深度图像，将肩、肘、腕和拳心映射到 Unity 场景。玩家面对飞鸟挥拳，系统以拳心和目标的连续三维轨迹判定主动命中。飞鸟的左右落点与胸前高度根据护架和前伸校准确定。第一人称击打圈标示推荐击打点，地影提供额外距离参照。

在 Windows 成品目录打开 `AngryGroupmates.exe`，选择「开始游戏」。按界面提示完成护架与前伸校准，`V` 切换视角。结算页可重开、查看拳击报告，或在带网格的三维场景回看本局骨架动作。

当前版本在三维复盘中限制肩部的位移与速度，并限制肘部弯曲方向的转速，减少伸直和遮挡恢复时的突然翻转。复盘支持视角切换、慢放、逐帧和原始观测对照。

## 开发入口

| 路径 | 内容 |
| --- | --- |
| `unity/class_project/` | Unity 场景、角色表现、HUD、结算和骨架复盘 |
| `src/depthstrike/` | Astra 采集、骨架与拳点融合、三维判定、回合和报告 |
| `configs/intercept.json` | 正式玩法、追踪参数与三维引导开关 |
| `Setup-Demo.ps1` / `Build-Demo.ps1` | 环境准备与 Windows 构建 |
| `scripts/package_windows_game.py` | 本地成品打包 |

开发环境使用 Windows x64、Python 3.12 和 Unity 6000.3.4f1。安装运行依赖、导入角色、无相机演示和打包的方法见 [运行与构建](docs/RUNNING.md)。

[系统设计](PROJECT.md) · [第三方来源](docs/THIRD_PARTY.md)
