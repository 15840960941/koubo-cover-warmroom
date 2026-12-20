# 口播封面 · 暖房间白描边固定模板（WorkBuddy Skill）

用户定稿的口播短视频封面样式：暖房间虚化暗角背景 + U2Net 抠图人物（头发和身体都描清晰白边）+ 黄白两行标题 + 左右黑底黄字胶囊标签 + 底部白字副标题（带半透明暗条）。画布 3:4，输出 2160×2880 PNG。

参考效果见 `assets/参考定稿.png`。

## 安装

把本目录整个放到 WorkBuddy 用户技能目录：

```
C:/Users/<你的用户名>/.workbuddy/skills/koubo-cover-warmroom/
```

即该目录下应有 `SKILL.md`、`scripts/`、`styles/`、`models/`、`assets/`。

## 下载模型

模型 `u2net.onnx` 约 176MB，超过 GitHub 单文件 100MB 上限，未随仓库分发。首次使用先下载：

```bash
python scripts/download_model.py
```

脚本从 ModelScope 下载并校验 SHA256（`8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491`）。

## 依赖

- Python 3.12，已装 `opencv-python`、`numpy`、`onnxruntime`
- WorkBuddy 的 `viral-cover` skill（提供渲染器和字体 YSBTH.ttf / PMZD.ttf）

若换机器，需修改 `scripts/make_cover.py` 顶部的 `RENDER`（渲染器路径）和 `PY312`（Python 路径）常量。

## 使用

对 WorkBuddy 说：「按封面模板出图」，并给出人像图和文字（主标题、副标题、可选标签）。主标题用 `/` 分行，第二行想变白用 `[[...]]` 包住，例如：

```
别让AI/[[从零开始]]
装上Github秒变学霸
```

具体规则见 `SKILL.md`。完整调用命令：

```bash
python scripts/make_cover.py <输入人像图> <输出png> "主标题/[[第二行]]" "副标题" "左标签" "右标签" [--face x,y,w,h]
```

## 文件说明

- `SKILL.md` —— 技能定义与触发说明
- `scripts/make_cover.py` —— 一键出图（抠图 + 描边 + 背景融合 + 调渲染器）
- `scripts/download_model.py` —— 模型下载与校验
- `styles/ad-revenue.json` —— 全部视觉参数
- `assets/参考定稿.png` —— 定稿样式参考
- `models/` —— 模型目录（首次运行下载脚本后生成 u2net.onnx）
