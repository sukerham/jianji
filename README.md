# 剪辑切片助手 v0.1.0

Windows 10 下使用的**完全离线**小工具：导入视频 → 语音转写（带时间）→ 按段落加入剪辑列表 → 导出单段或合并导出。

## 环境

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/)：`ffmpeg.exe`、`ffprobe.exe` 放在系统 PATH，或拷贝到本项目下的 `ffmpeg/` 目录。

## 安装与运行

```powershell
cd 本项目目录
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

也可安装为可执行入口（便于 PATH 调用）：

```powershell
pip install -e .
jianji
```

## 离线转写（可选）

```powershell
pip install faster-whisper
```

在界面「Whisper 模型目录」中填写本机 **CTranslate2** 格式模型路径；不填或失败时使用内置**模拟段落**，仍可验证剪辑与导出流程。

已支持在「转写段落」手动导入 SRT；点击「转写（离线）」时也会优先检查并复用同目录下与当前视频时长匹配的历史 SRT，从而减少重复转写。

## 项目文件

「文件 → 保存/打开项目」使用 `*.jianji.json`，保存当前视频路径、转写段落、剪辑列表及模型相关选项。

## 日志与闪退排查

- 应用启动后会自动写日志到：`%LOCALAPPDATA%\Jianji\logs\app.log`
- 日志按大小自动轮转：`app.log`、`app.log.1`...
- 若出现底层崩溃（如 C 扩展/解码器导致），可检查：`%LOCALAPPDATA%\Jianji\logs\fault.log`
- 复现闪退后，把上述日志文件打包发给开发者，通常能定位到最后一步操作和异常堆栈。

## v0.1 范围说明

- 预览依赖系统解码器；导出依赖 FFmpeg。
- 合并导出采用重新编码（H.264/AAC），兼容性优先。
