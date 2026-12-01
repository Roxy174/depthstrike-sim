# 运行与构建

现成 Windows 包可直接启动 `AngryGroupmates.exe`。游戏所需的 `AngryGroupmates_Data/`、`runtime/` 和同目录文件放在一起。

## 从源码构建

使用 Windows x64、Python 3.12、Unity Hub 和 Unity `6000.3.4f1`。先取得原项目使用的 Mixamo X Bot FBX。导入时保留仓库中的 `.fbx.meta`，项目中的预制体依靠该文件维持 Unity 引用。安装 [Orbbec Astra OpenNI SDK](https://github.com/orbbec/OpenNI_SDK) 后，选取同一目录下含 `OpenNI2.dll` 和 `OpenNI2/Drivers/orbbec.dll` 的 Windows x64 运行时。

在仓库根目录打开 PowerShell，按本机安装位置填写下面的两个路径。

```powershell
./Setup-Demo.ps1 -Astra -OpenNIRuntime 'C:/SDK/OpenNI2/Redist' -CharacterFbx 'C:/Assets/X Bot.fbx'
./Build-Demo.ps1
```

`Setup-Demo.ps1` 创建 `.venv`、安装 Python 依赖、导入本机素材，并从官方地址下载姿态和手部模型。Unity 安装在非默认路径时，向 `Build-Demo.ps1` 传入 `-UnityEditor 'C:/Unity/Editor/Unity.exe'`。

构建产物位于 `outputs/product-player/main/`，该目录的运行时清单指向当前工程的 `.venv`。可在 Unity Hub 打开 `unity/class_project/` 并编辑 `Assets/AngryGroupmates/Scenes/Grassland.unity`。正式硬件游玩和结算验证从 Windows 成品运行。

只做无相机演示时，可用 `./Setup-Demo.ps1 -CharacterFbx 'C:/Assets/X Bot.fbx'` 安装演示依赖。连 Astra 时追加 `-Astra` 和 `-OpenNIRuntime`。

## 启动和打包

接上 Astra 后运行成品并点击「开始游戏」。无相机的确定性演示使用同一个菜单，按下开始后由合成双手完成关卡。

```powershell
& ./outputs/product-player/main/AngryGroupmates.exe --depthstrike-direct-demo --depthstrike-mute
```

制作带本机运行时的独立拷贝，目标目录使用尚未存在的路径。

```powershell
& ./.venv/Scripts/python.exe scripts/package_windows_game.py 'outputs/愤怒的群友 Windows'
```

三维复盘和拳击报告从结算进入。游戏的数值回合记录默认位于 `%USERPROFILE%\AppData\LocalLow\DefaultCompany\Angry Groupmates\rounds`。也可通过 `DEPTHSTRIKE_SESSION_ROOT` 指定本机记录目录。
