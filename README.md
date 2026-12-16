# Qwen Realtime Voice Agent CLI

运行后立即开始双工语音：持续采集麦克风、播放模型语音；主对话会话采用手动提交音频，另开独立上下文的打断检测会话，仅在明确识别到“等等等等”（连续四个“等”）时取消当前回答。内置本地 Python 工具路由，并可加载多个 MCP stdio / Streamable HTTP 服务。

> 注意：这是按 Qwen-Audio-Realtime WebSocket 事件协议编写的参考实现。你提供的 MaaS URL、模型权限、音色和 Function Calling 能力必须在自己的百炼/MaaS 工作空间中实际验证。程序不会替你创建或开通模型。

## 1. 安装

Python 3.10+。

### macOS
```bash
brew install portaudio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Ubuntu / Debian
```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev python3-dev
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows
建议使用 Python 3.10–3.12，并安装匹配架构的 PyAudio wheel；然后：
```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 配置密钥

```bash
cp .env.example .env
```
编辑 `.env`，填写 `DASHSCOPE_API_KEY`。不要提交 `.env` 或把密钥写进源码。

默认 URL 保留了提问者示例中的 MaaS 地址。如果控制台提供的 endpoint 不同，请设置 `DASHSCOPE_REALTIME_URL`。URL 中的 `model=` 应与已开通模型一致。

## 3. 启动

```bash
python voice_agent.py
```

禁用 MCP：
```bash
python voice_agent.py --no-mcp
```

调试日志（控制台显示 DEBUG 级别）：
```bash
python voice_agent.py -v
```

### 启动状态与故障日志

启动后会依次显示环境配置、MCP 工具初始化、音频设备初始化、Realtime 连接和会话就绪状态。日志自动写入项目目录下的 `logs/voice_agent.log`，默认记录 INFO 及以上级别；使用 `-v` 可同时在控制台查看 DEBUG 信息。未处理异常会自动记录完整 traceback，并在终端提示日志路径。

运行日志采用 UTF-8 编码和轮转机制：单个文件达到 5 MB 后轮转，最多保留 5 个备份（例如 `voice_agent.log.1`）。

对话历史另存为 `logs/conversations.jsonl`，采用 JSON Lines 格式追加写入，每次启动生成独立 `session_id`。记录内容包括用户/AI 转写文本、插话事件、工具名称/参数/返回结果、服务端错误和响应结束状态；每条记录立即 flush，程序异常退出时尽量保留已写入内容。注意：工具参数和返回结果可能包含文件内容或其他敏感信息，分享历史文件前请先检查并脱敏。

## 4. 内置工具

- `get_local_time`：返回本机时区时间
- `calculate`：安全的基础四则运算（不使用 eval）

## 5. MCP 配置

编辑 `mcp_servers.json`。支持多个 MCP server：

### stdio 示例
```json
{
  "mcpServers": {
    "filesystem": {
      "transport": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
    }
  }
}
```

### Streamable HTTP 示例
```json
{
  "mcpServers": {
    "my_remote": {
      "transport": "streamable_http",
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {}
    }
  }
}
```

工具名称会加上服务名前缀，例如 `mcp_filesystem_read_file`，避免不同服务器的同名工具冲突。请只连接可信 MCP server；MCP 工具可能读取、写入或删除文件，也可能执行外部操作。为文件系统 MCP 限定最小目录权限。

## 6. 打断机制与已知边界

- 主对话会话使用 `turn_detection: null`（push-to-talk / 手动提交），普通 VAD 起音不会直接取消模型回答。
- 独立打断会话不共享主对话历史、不注册工具、只输出 `INTERRUPT` 或 `IGNORE`；当前仅完整识别“等等等等”（连续四个“等”）才触发打断。
- 普通用户语音在 AI 空闲时转发给主会话；AI 播放期间先暂存语音，只有打断检测确认后才取消当前响应并把这段语音交给主会话。
- `INTERRUPT_VAD_THRESHOLD` 与 `INTERRUPT_VAD_SILENCE_MS` 只控制独立检测会话的语音分段；默认值分别为 `0.65` 和 `500`。
- 这是独立语义检测，不是声学回声消除（AEC）。检测器仍会收到麦克风采集到的扬声器声音；严格口令能降低误判，但不能保证消除回声误触发。建议先用耳机验证，再考虑加入 WebRTC AEC。
- 客户端清空待播队列并刷新声卡输出缓冲；声卡驱动中已经提交的极短音频片段不一定能被撤回。
- 音频输入 16 kHz mono PCM16，输出 24 kHz mono PCM16。若服务端实际要求不同格式，应按模型文档调整。
- 当前实现为单会话 CLI；MCP 工具异步执行，支持多个 MCP server。
- 对有副作用的工具，建议在 MCP 服务端增加确认机制/权限控制；不要把任意 shell 执行工具无保护地暴露给模型。
- 如模型端要求的工具 schema 与当前 `type=function` + `function` 包装不同，请按你所用模型版本的官方文档调整 `ToolRouter.definitions()`。

## 7. 每轮费用统计

程序会在每轮主会话 `response.done` 时读取服务端返回的 Usage，并在下一轮 AI 回复开始时显示上一轮费用、主会话累计费用和独立打断检测会话累计费用。费用明细同时写入 `logs/conversations.jsonl` 的 `billing_usage` 事件。

- 默认 `QWEN_BILLING_REGION=beijing`，适用于当前示例中的北京地域 MaaS endpoint；新加坡部署可设置为 `singapore`。
- 金额以 USD 显示，单价按 Qwen Audio 3.1 Realtime Flash 官方价格表配置。
- 只有服务端返回完整的音频/文本 Token 分类 Usage 时才计算费用；若当前 MaaS endpoint 不返回 Usage 或明细不完整，会明确显示“暂不可计算”，不会用猜测的音频时长冒充账单。
- 当输出同时包含音频和文本时，按官方规则只计算音频输出费用；纯文本输出才计算文本输出费用。
- 独立打断检测会话单独累计。服务端未返回该会话 Usage 时，该部分不会计入已统计合计。

## 8. 官方协议参考

- Qwen-Audio-Realtime 指南：https://www.alibabacloud.com/help/en/model-studio/qwen-audio-realtime-user-guides
- WebSocket 接入与打断事件：https://www.alibabacloud.com/help/en/model-studio/audio-realtime-websocket-access
- 服务端事件 / Function Calling：https://www.alibabacloud.com/help/en/model-studio/qwen-audio-realtime-server-events
- MCP Python SDK：https://github.com/modelcontextprotocol/python-sdk
