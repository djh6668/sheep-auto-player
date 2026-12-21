---
name: sheep-auto-player
description: Use when the user wants local Windows WeChat 羊了个羊 screenshot-based tile matching, partial tile inference, multi-step planning or guarded automatic clicks.
---

# Windows 微信选牌助手 v0.5.2

在 Windows 上按 README.md 配置本目录的 Python 虚拟环境。先分清用户要离线分析、预览还是实机点击。

- 离线验证用 README.md 中的单元测试命令。分析时区分可见明牌、局部推断与完全未知的牌。
- 预览时从空底槽开始，运行本目录的 start.cmd，按提示框选区域与模板。仅预览时按 Esc 退出。
- 仅在用户明确授权点击后启动对应模式。探索和长局可能占用第六格或导致失败，先说明风险。不要擅自使用道具或重开。
- 牌面或底槽识别异常时停止，重新核对窗口与模板。报告实际结果，不承诺通关。
