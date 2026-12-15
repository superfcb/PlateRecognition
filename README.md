# 车牌识别（PlateRecognition）

这是一个基于 PyTorch / YOLOv5 检测与 CRNN 识别的中文车牌识别桌面应用。
支持图片、视频、多车牌、车牌颜色识别，并附带一个可批量处理的命令行工具。

> 原文件夹只保留了打包后的 `PlateRecognition.exe` 和 `_internal` 运行库；
> 本次已把源码恢复到 `app/`，修复了若干可见缺陷并增强了识别流程与界面。

![界面预览](docs/screenshot.png)

## 本次改进

### 看得见的修复

- **中文车牌标签不再丢字**。旧版按当前工作目录的相对路径寻找 `fonts/platech.ttf`，
  打包后实际找不到字体文件，于是退回 OpenCV 的纯英文绘制，结果里的
  “鄂F8888警” 只剩 “F8888”。现在字体路径来自资源目录，且字体只加载一次。
- **识别结果可以查看、复制和导出**。新增结果列表，显示车牌号、颜色、
  置信度和（视频中的）出现帧数；支持复制车牌、导出 CSV。
- **识别前可预览原图 / 视频首帧**，文件尺寸、帧率等信息会显示在预览标题旁。
- **输出文件不再藏进 `_internal`**。结果统一保存到程序旁边的 `results/`，
  文件名带 `_recognized`，重名时自动加序号，不会覆盖上一次结果。
- **修复快速模式的限制**。旧版勾选快速模式时强制要求 CUDA；现在 CPU 也能用
  快速模式（检测输入 512，视频每 2 帧识别一次），输出视频仍保持原帧率。
- **更稳的视频结果**。短时投票平滑会抑制单帧误识别造成的字符/颜色闪烁；
  格式校验会过滤掉“危险品”标识牌、“粤L” 之类的明显误检。
- **更友好的细节**：
  - 窗口启动时不会立即导入 PyTorch，界面更早出现；
  - YOLOv5 工具中未在推理路径使用的 matplotlib / pandas / seaborn / scipy
    改为按需导入，避免首次识别时加载无关库和字体缓存警告；
  - 修复 vendored YOLOv5 代码无条件导入 `thop` 的问题（缺 thop 时仍可推理）；
  - GPU 加载或运行失败时自动回退到 CPU 并重试；
  - 图片输入支持中文路径；输出图片也使用安全写入；
  - 崩溃或失败信息写入 `logs/plate_recognition.log`；
  - 支持 `Ctrl+O` 选择文件、`F5` 开始识别、`Esc` 停止视频识别。

### 工程化改进

- 源码结构清晰：`app/` 为应用源码、`tests/` 为测试、`build/` 为打包脚本。
- 新增命令行入口，可批量处理目录、递归子目录，输出 JSON / CSV。
- 新增无模型依赖的快速单元测试，以及可选的真实模型集成测试。
- 补充了 `requirements.txt`、`requirements-dev.txt`、GPL-3.0 许可与
  `NOTICE.md` 来源说明。

## 直接使用

1. 双击 `PlateRecognition.exe`。
2. 点击“选择图片 / 视频”选择文件。
3. 根据需要勾选：
   - **识别车牌颜色**：识别蓝、黄、绿、白、黑五种车牌底色；
   - **快速模式**：512 输入尺寸；视频每隔一帧做一次检测/识别；
   - **视频结果平滑**：用最近若干帧做加权投票，让视频里的文字更稳定。
4. 点击“开始识别”。完成后：
   - 预览区显示带标签框的结果图/最后一帧；
   - 右侧“识别结果”列出所有号牌；
   - “打开结果”打开输出文件，“打开文件夹”打开 `results/`；
   - “复制车牌”复制当前选中的行（未选中时复制全部）；
   - “导出 CSV”把当前结果另存为 Excel 可打开的 UTF-8 CSV。

输出目录为程序所在目录下的 `results/`，例如
`results/police_recognized.jpg`；同名文件不会被覆盖，而是生成
`police_recognized_2.jpg` 等。

原版程序保留为 `PlateRecognition_legacy.exe`，与新版共用同一份 `_internal`
运行库，可用于回退；不需要时可以直接删除。

## 从源码运行

需要 Python 3.12；GPU 可选。先安装依赖：

```powershell
python -m pip install -r requirements.txt
```

启动界面：

```powershell
python app\plate_ui.py
```

也可以双击 `run_source.bat` 启动（没有 `pythonw` 时会退回 `python`）。

### 命令行批量识别

```powershell
# 处理整个目录
python app\cli.py --input imgs --output results

# 处理单个视频：CPU、每 3 帧识别一次、不识别颜色，另存 JSON 和 CSV
python app\cli.py --input 2.mp4 --output results --device cpu --stride 3 --no-color --json results\video.json --csv results\video.csv
```

命令行参数：

| 参数 | 说明 |
| --- | --- |
| `--input` | 图片/视频文件或目录（目录会递归查找） |
| `--output` | 输出目录，默认 `results/` |
| `--device auto/cpu/cuda` | 运行设备，默认自动优先 GPU |
| `--is-color / --no-color` | 是否识别车牌颜色（默认识别） |
| `--img-size` | 检测输入尺寸，默认 640 |
| `--conf-thres` | 检测置信度阈值，默认 0.3 |
| `--iou-thres` | NMS IoU 阈值，默认 0.5 |
| `--stride` | 视频跳帧步长，默认 1 |
| `--no-smooth` | 关闭视频结果平滑 |
| `--no-validate` | 关闭号牌格式校验（默认开启，可过滤“危险品”告示牌等误检） |
| `--json` / `--csv` | 额外保存结构化结果 |

## 测试

快速单元测试（不加载模型）：

```powershell
python -m unittest discover -s tests -p "test_basics.py" -v
```

真实模型测试（会加载 PyTorch 与权重）：

```powershell
$env:PLATE_RUN_MODEL_TESTS='1'
python -m unittest discover -s tests -p "test_recognition.py" -v
```

在 15 张 `imgs/` 示例图片上验证时，格式校验过滤掉了两个明显误检
（水印碎片“粤L”、货车尾门上的“危险品”告示），其余有效号牌均保留。
其中 `imgs/tmp8F1F.png` 本来就没有可见车牌，因此没有输出号牌是正确结果。

## 构建 Windows 程序

构建前安装开发依赖：

```powershell
python -m pip install -r requirements-dev.txt
```

完整构建（生成新的 `dist\PlateRecognition\`，包含完整 `_internal`）：

```powershell
powershell -ExecutionPolicy Bypass -File .\build\build.ps1
```

仅刷新可执行文件（复用与当前依赖匹配的 `_internal` 运行目录，速度快）：

```powershell
powershell -ExecutionPolicy Bypass -File .\build\build.ps1 -ExeOnly
```

`-ExeOnly` 的产物在 `.build\exe_only\PlateRecognition.exe`，把它放到现有
`_internal` 目录旁边即可。依赖库版本变化时请使用完整构建。

## 目录结构

```text
PlateRecognition/
├─ PlateRecognition.exe       打包后的主程序
├─ _internal/                 PyInstaller 运行时（torch、OpenCV、Tk 等）
├─ app/
│  ├─ plate_ui.py             Tkinter 界面
│  ├─ cli.py                  命令行入口
│  ├─ pipeline.py             图片/视频识别流程
│  ├─ detect_plate.py         YOLOv5 检测 + 车牌裁剪
│  ├─ tracking.py             视频结果平滑与聚合
│  ├─ media.py                图片/视频读写
│  ├─ app_paths.py            资源与输出目录
│  ├─ plate_recognition/      CRNN 识别网络与工具
│  ├─ models/ utils/          检测模型定义与 YOLOv5 工具
│  ├─ assets/ fonts/ weights/ 图标、字体、模型权重
│  └─ ...
├─ tests/
├─ build/
├─ imgs/                      示例图片（含内容与扩展名不一致的样例，程序可正常读取）
├─ 2.mp4                      示例视频
├─ results/                   运行时生成的结果目录
├─ logs/                      运行时生成的日志目录
├─ requirements.txt
├─ requirements-dev.txt
├─ NOTICE.md
└─ LICENSE
```

> 这是本地完整分发目录的结构。上传 GitHub 时，`.gitignore` 默认排除了
> `_internal/`、两个打包后的 `.exe` 和 44 MB 的示例视频 `2.mp4`：前者体积过大，
> 后两者适合放到 GitHub Releases 或由使用者从源码构建。源码、模型权重、字体、
> 示例图片、测试和文档仍会正常进入仓库。若想把 `2.mp4` 也放进仓库，只需删除
> `.gitignore` 中 `/2.mp4` 那一行。

## 用 GitHub Desktop 上传

1. 打开并登录 GitHub Desktop（如果还没有账号，先注册 GitHub）。
2. 菜单 **File → Add Local Repository...**，选择本目录 `PlateRecognition`。
3. 如果 GitHub Desktop 提示该目录还不是 Git 仓库，点击它提供的
   **create a repository here / 在此创建仓库** 链接，仓库名填 `PlateRecognition`，
   不要勾选“Initialize with README”（项目里已经有 README）。
4. 回到主界面，确认变更列表里**没有** `_internal/` 和 `.exe`。填写提交说明
   （如 `Initial commit`），点击 **Commit to main**。
5. 点击顶部的 **Publish repository**，填写仓库名，选择公开或私有，
   然后确认发布。
6. 以后修改文件后：在左侧确认需要提交的变更 → 填写说明 → **Commit to main**
   → **Push origin**。

打包后的 `PlateRecognition.exe` 和完整的 `_internal/` 不要提交到普通 Git
仓库：其中单个 DLL 超过 GitHub 的 100 MB 文件限制。需要用 GitHub Releases 发布
时，可以在 GitHub 网页的仓库页面创建 Release 并上传压缩包；当前这套带 CUDA
运行库的分发包约 4.7 GB，超过了 GitHub Release 单文件 2 GB 的限制，发布前需要
改用 CPU 版 PyTorch 打包，或把运行库拆成多个压缩包。

## 已知限制

- 识别精度取决于原有检测/识别模型；模糊、严重倾斜或被遮挡的车牌仍可能识别错误。
- 输出视频固定为 MP4（mp4v 编码），**不包含原视频音轨**。如需带声音的结果，
  可以用 ffmpeg 把原音轨合并进去：
  `ffmpeg -i 2.mp4 -i results\2_recognized.mp4 -c copy -map 0:a? -map 1:v results\merged.mp4`
  该命令需要系统已安装 ffmpeg，本项目运行不依赖 ffmpeg。
- `_internal/result_ui/` 中的旧版结果文件是上一版程序留下的，本次未删除；
  新版本不再写入该目录，可以自行清理。
- 仅在 Windows 上测试；命令行中图片/视频路径已做中文文件名兼容处理，
  视频输出若遇特殊编码器问题可改用 `--output` 指定纯英文目录。

## 许可与来源

检测/识别核心代码与模型权重来自
[we0091234/Chinese_license_plate_detection_recognition](https://github.com/we0091234/Chinese_license_plate_detection_recognition)
（GPL-3.0），详见 [NOTICE.md](NOTICE.md)。本分发整体按 GPL-3.0 提供，
完整许可文本见 [LICENSE](LICENSE)。
