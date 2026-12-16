#!/usr/bin/env python3
"""Qwen Realtime voice CLI with local Python tools and MCP stdio/HTTP servers."""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import pyaudio
import websockets
from dotenv import load_dotenv

LOG = logging.getLogger("voice-agent")
APP_DIR = Path(__file__).resolve().parent
LOG_DIR = APP_DIR / "logs"
LOG_FILE = LOG_DIR / "voice_agent.log"
HISTORY_FILE = LOG_DIR / "conversations.jsonl"
RATE_IN = 16000
RATE_OUT = 24000
CHUNK = 1600  # 100 ms at 16 kHz
CHANNELS = 1


class ConversationHistory:
    """Append-only JSONL transcript and tool-call history, one session per run."""
    def __init__(self, path: Path, model: str):
        self.path = path
        self.session_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.write("session_start", model=model)

    def write(self, event: str, **fields):
        from datetime import datetime
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "session_id": self.session_id,
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()


def schema_object(properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict], Any]
    source: str = "local"


class ToolRouter:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def add(self, tool: Tool):
        if tool.name in self.tools:
            raise ValueError(f"重复的工具名称: {tool.name}")
        self.tools[tool.name] = tool

    def definitions(self) -> list[dict]:
        # Qwen-Audio Realtime Function Calling uses the function object form.
        return [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        } for t in self.tools.values()]

    async def call(self, name: str, args: dict) -> Any:
        tool = self.tools.get(name)
        if not tool:
            raise ValueError(f"未注册的工具: {name}")
        result = tool.handler(args)
        if asyncio.iscoroutine(result):
            result = await result
        return result


def register_local_tools(router: ToolRouter):
    def get_time(_: dict):
        from datetime import datetime
        return {"local_time": datetime.now().astimezone().isoformat()}

    def calculate(args: dict):
        # Deliberately small safe arithmetic parser; no eval().
        import ast, operator
        ops = {
            ast.Add: operator.add, ast.Sub: operator.sub,
            ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
            ast.Pow: operator.pow, ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }
        def walk(node):
            if isinstance(node, ast.Expression):
                return walk(node.body)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                if isinstance(node.op, ast.Pow) and abs(node.right.value) > 8:
                    raise ValueError("指数过大")
                return ops[type(node.op)](walk(node.left), walk(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                return ops[type(node.op)](walk(node.operand))
            raise ValueError("只允许数字及 + - * / // % ** 和括号")
        tree = ast.parse(args["expression"], mode="eval")
        return {"expression": args["expression"], "result": walk(tree)}

    router.add(Tool(
        "get_local_time", "获取本机当前日期和时间",
        schema_object({}), get_time))
    router.add(Tool(
        "calculate", "计算简单数学表达式，例如 (12+3)*4",
        schema_object({"expression": {"type": "string"}}, ["expression"]),
        calculate))


class MCPManager:
    """Connect configured MCP servers and expose their tools through ToolRouter."""
    def __init__(self, router: ToolRouter, config_path: str | None):
        self.router = router
        self.config_path = config_path
        self.exit_stack = None
        self.sessions = []

    async def connect(self):
        if not self.config_path:
            LOG.info("已跳过 MCP 连接（--no-mcp）")
            return
        path = self.config_path
        LOG.info("正在读取 MCP 配置：%s", Path(path).resolve())
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
        from contextlib import AsyncExitStack
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client, StdioServerParameters
        self.exit_stack = AsyncExitStack()
        await self.exit_stack.__aenter__()

        # HTTP transport is optional and available in current MCP Python SDK.
        try:
            from mcp.client.streamable_http import streamablehttp_client
        except ImportError:
            streamablehttp_client = None

        for server_name, spec in config.get("mcpServers", {}).items():
            transport = spec.get("transport", "stdio")
            LOG.info("正在连接 MCP 服务：%s（%s）", server_name, transport)
            if transport == "stdio":
                params = StdioServerParameters(
                    command=spec["command"],
                    args=spec.get("args", []),
                    env={**os.environ, **spec.get("env", {})},
                )
                timeout_seconds = float(spec.get("timeout", 20))
                LOG.info("正在启动 MCP 子进程：%s", spec["command"])
                # Do not wrap enter_async_context() in asyncio.wait_for().
                # wait_for() runs the coroutine in a separate task, but AnyIO's
                # stdio_client owns a task group/cancel scope that must be exited
                # from the same task that entered it. The previous pattern could
                # leave the MCP stdio transport in a broken state on Windows.
                read, write = await self.exit_stack.enter_async_context(
                    stdio_client(params)
                )
                LOG.info("MCP 子进程已启动，stdio 通道已建立：%s", server_name)
                session = await self.exit_stack.enter_async_context(ClientSession(read, write))
            elif transport in ("http", "streamable_http"):
                if streamablehttp_client is None:
                    raise RuntimeError("当前 mcp SDK 不支持 Streamable HTTP，请升级 mcp")
                timeout_seconds = float(spec.get("timeout", 20))
                url = spec["url"]
                headers = spec.get("headers", {})
                read, write, *_ = await self.exit_stack.enter_async_context(
                    streamablehttp_client(url, headers=headers))
                session = await self.exit_stack.enter_async_context(ClientSession(read, write))
            else:
                raise ValueError(f"MCP transport 不支持: {transport}")

            LOG.info("正在执行 MCP 初始化握手：%s（超时 %.0f 秒）", server_name, timeout_seconds)
            await asyncio.wait_for(session.initialize(), timeout=timeout_seconds)
            LOG.info("MCP 初始化握手完成：%s", server_name)
            self.sessions.append((server_name, session))
            LOG.info("正在获取 MCP 工具列表：%s", server_name)
            result = await asyncio.wait_for(session.list_tools(), timeout=timeout_seconds)
            LOG.info("MCP 工具列表获取完成：%s（%d 个工具）", server_name, len(result.tools))
            for remote in result.tools:
                # Prefix avoids collisions across multiple MCP servers.
                exposed_name = f"mcp_{server_name}_{remote.name}"
                input_schema = remote.inputSchema or schema_object({})
                async def invoke(args, s=session, original=remote.name):
                    result = await s.call_tool(original, arguments=args)
                    parts = []
                    for item in (result.content or []):
                        if getattr(item, "text", None):
                            parts.append(item.text)
                        else:
                            parts.append(str(item))
                    payload = {"content": parts, "isError": bool(result.isError)}
                    if result.structuredContent is not None:
                        payload["structuredContent"] = result.structuredContent
                    return payload
                self.router.add(Tool(
                    exposed_name,
                    f"[MCP:{server_name}] {remote.description or remote.name}",
                    input_schema, invoke, source=f"mcp:{server_name}"))
            LOG.info("MCP %s 已连接，发现 %d 个工具", server_name, len(result.tools))
        if not config.get("mcpServers"):
            LOG.info("MCP 配置中没有启用的服务")

    async def close(self):
        if self.exit_stack:
            await self.exit_stack.aclose()


class AudioIO:
    """Dedicated capture and playback threads; speech_started flushes stale playback."""
    def __init__(self):
        self.pa = pyaudio.PyAudio()
        self.mic = None
        self.spk = None
        self.spk_lock = threading.Lock()

        # Log device capabilities before opening streams. Use %r so unusual
        # Windows device names cannot break console encoding.
        try:
            count = self.pa.get_device_count()
            LOG.info("检测到 %d 个 PortAudio 音频设备", count)
            for index in range(count):
                try:
                    info = self.pa.get_device_info_by_index(index)
                    LOG.info(
                        "音频设备[%d] name=%r input=%s output=%s default_rate=%s",
                        index, info.get("name"),
                        info.get("maxInputChannels", 0),
                        info.get("maxOutputChannels", 0),
                        info.get("defaultSampleRate"),
                    )
                except Exception:
                    LOG.exception("读取音频设备[%d]信息失败", index)
        except Exception:
            LOG.exception("枚举音频设备失败")

        try:
            LOG.info("正在打开麦克风：rate=%s, channels=1, chunk=%s", RATE_IN, CHUNK)
            started = time.monotonic()
            self.mic = self.pa.open(
                format=pyaudio.paInt16, channels=1, rate=RATE_IN,
                input=True, frames_per_buffer=CHUNK,
            )
            LOG.info("麦克风打开成功，耗时 %.2f 秒", time.monotonic() - started)

            LOG.info("正在打开扬声器：rate=%s, channels=1, chunk=%s", RATE_OUT, CHUNK)
            started = time.monotonic()
            self.spk = self.pa.open(
                format=pyaudio.paInt16, channels=1, rate=RATE_OUT,
                output=True, frames_per_buffer=CHUNK,
            )
            LOG.info("扬声器打开成功，耗时 %.2f 秒", time.monotonic() - started)
        except Exception:
            LOG.exception("音频设备初始化失败")
            for stream in (self.mic, self.spk):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        LOG.debug("关闭未完成的音频流失败", exc_info=True)
            self.pa.terminate()
            raise

        self.play_q: queue.Queue[bytes | None] = queue.Queue(maxsize=80)
        self.stop_event = threading.Event()
        self.playing_event = threading.Event()
        self.player = threading.Thread(target=self._play_loop, daemon=True)
        self.player.start()
        LOG.info("麦克风和扬声器均已就绪")

    def _play_loop(self):
        while not self.stop_event.is_set():
            try:
                data = self.play_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if data is None:
                break
            try:
                with self.spk_lock:
                    if self.stop_event.is_set():
                        break
                    self.playing_event.set()
                    try:
                        self.spk.write(data)
                    finally:
                        self.playing_event.clear()
            except Exception:
                if self.stop_event.is_set():
                    LOG.debug("关闭期间结束音频写入", exc_info=True)
                else:
                    LOG.exception("音频播放失败，停止播放线程")
                break

    def read_mic(self) -> bytes:
        return self.mic.read(CHUNK, exception_on_overflow=False)

    def enqueue_audio(self, data: bytes):
        try:
            self.play_q.put_nowait(data)
        except queue.Full:
            LOG.warning("播放队列积压，丢弃一帧音频")

    def interrupt_playback(self):
        # Empty queued audio. A currently-writing frame may finish; stop/start
        # flushes PortAudio's output buffer on common host audio backends.
        while True:
            try:
                self.play_q.get_nowait()
            except queue.Empty:
                break
        try:
            with self.spk_lock:
                if not self.stop_event.is_set() and self.spk.is_active():
                    self.spk.stop_stream()
                    self.spk.start_stream()
        except Exception:
            LOG.debug("播放流刷新失败", exc_info=True)

    def close(self):
        self.stop_event.set()
        try:
            self.play_q.put_nowait(None)
        except queue.Full:
            pass
        # Never close the PortAudio stream while the playback thread is in write().
        self.player.join(timeout=5)
        with self.spk_lock:
            for stream in (self.mic, self.spk):
                try:
                    if stream.is_active():
                        stream.stop_stream()
                    stream.close()
                except Exception:
                    LOG.debug("关闭音频流时发生异常", exc_info=True)
        self.pa.terminate()


async def run(args):
    print("[1/5] 正在加载环境配置…", flush=True)
    load_dotenv()
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置 DASHSCOPE_API_KEY（可写入 .env）")
    url = os.getenv(
        "DASHSCOPE_REALTIME_URL",
        "wss://llm-ag792a4ngxcuqccy.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-realtime-flash",
    )
    model = os.getenv("DASHSCOPE_REALTIME_MODEL", "qwen-audio-3.1-realtime-flash")
    voice = os.getenv("DASHSCOPE_VOICE", "longanqian")
    vad_type = os.getenv("REALTIME_VAD", "server_vad")
    LOG.info("运行参数：model=%s, voice=%s, VAD=%s", model, voice, vad_type)

    router = ToolRouter()
    register_local_tools(router)
    mcp_manager = MCPManager(router, args.mcp_config)
    print("[2/5] 正在初始化 MCP 工具…", flush=True)
    await mcp_manager.connect()
    LOG.info("工具注册完成：共 %d 个", len(router.tools))
    print("[3/5] 正在初始化麦克风和扬声器…", flush=True)
    LOG.info("开始初始化音频设备")
    audio = AudioIO()
    LOG.info("音频设备初始化完成")
    history = ConversationHistory(HISTORY_FILE, model)
    headers = {"Authorization": f"Bearer {api_key}"}
    detector_ws = None
    print("[4/5] 音频设备就绪，正在连接 Qwen Realtime…", flush=True)
    LOG.info("正在建立 Qwen Realtime WebSocket 连接：%s", url.split("?")[0])

    try:
        # websockets 14+ uses additional_headers; older releases use extra_headers.
        try:
            ws_cm = websockets.connect(url, additional_headers=headers, max_size=16 * 1024 * 1024)
        except TypeError:
            ws_cm = websockets.connect(url, extra_headers=headers, max_size=16 * 1024 * 1024)

        async with ws_cm as ws:
            LOG.info("WebSocket 已连接，等待 session.created")
            # Wait for session.created before configuring.
            first = json.loads(await ws.recv())
            LOG.info("收到服务端首事件：%s", first.get("type", "unknown"))
            if first.get("type") != "session.created":
                LOG.info("连接首事件: %s", first.get("type"))
            vad_threshold = float(os.getenv("INTERRUPT_VAD_THRESHOLD", os.getenv("VAD_THRESHOLD", "0.65")))
            vad_silence_ms = int(os.getenv("INTERRUPT_VAD_SILENCE_MS", os.getenv("VAD_SILENCE_MS", "500")))
            LOG.info("独立打断检测 VAD 参数：threshold=%.2f, silence_duration_ms=%d", vad_threshold, vad_silence_ms)
            session_cfg = {
                "modalities": ["text", "audio"],
                "voice": voice,
                "input_audio_format": "pcm",
                "output_audio_format": "pcm",
                # The main session handles ordinary user turns with server VAD.
                # The separate detector only receives microphone audio during playback.
                "turn_detection": {"type": "server_vad", "threshold": vad_threshold,
                                   "silence_duration_ms": vad_silence_ms,
                                   "create_response": False, "interrupt_response": False},
                "tools": router.definitions(),
                "tool_choice": "auto",
            }
            await ws.send(json.dumps({"type": "session.update", "session": session_cfg}))
            # Ensure server accepted session config before first mic frame.
            while True:
                evt = json.loads(await ws.recv())
                if evt.get("type") == "session.updated":
                    break
                if evt.get("type") == "error":
                    raise RuntimeError(evt.get("error", {}).get("message", str(evt)))
                LOG.debug("初始化事件: %s", evt.get("type"))
            LOG.info("Realtime 会话配置成功")
            # A second, context-isolated session only classifies interruption commands.
            try:
                detector_cm = websockets.connect(url, additional_headers=headers,
                                                 max_size=16 * 1024 * 1024)
            except TypeError:
                detector_cm = websockets.connect(url, extra_headers=headers,
                                                 max_size=16 * 1024 * 1024)
            detector_ws = await detector_cm.__aenter__()
            detector_first = json.loads(await detector_ws.recv())
            if detector_first.get("type") != "session.created":
                raise RuntimeError(f"打断检测会话初始化异常：{detector_first.get('type')}")
            detector_cfg = {
                "modalities": ["text"],
                "instructions": (
                    "你是独立语音打断检测器，不是聊天助手。只有清楚听到用户本人直接、完整地说出‘等等等等’"
                    "（连续四个‘等’）时，才输出 INTERRUPT。只听到一到三个‘等’、其他停止表达、普通对话、"
                    "问句、附和、环境声或含糊语音，一律输出 IGNORE。像是助手正在播放的语音或扬声器回声时，"
                    "不得当成用户口令，输出 IGNORE。必须只输出 INTERRUPT 或 IGNORE，不得解释或复述。"
                ),
                "input_audio_format": "pcm",
                "turn_detection": {"type": "server_vad", "threshold": vad_threshold,
                                   "silence_duration_ms": vad_silence_ms},
            }
            await detector_ws.send(json.dumps({"type": "session.update", "session": detector_cfg}))
            while True:
                ack = json.loads(await detector_ws.recv())
                if ack.get("type") == "session.updated":
                    break
                if ack.get("type") == "error":
                    raise RuntimeError(f"打断检测会话配置失败：{ack.get('error', {})}")
            LOG.info("独立打断检测会话已就绪（独立上下文、无工具、纯文本判定）")
            history.write("interrupt_detector_ready", vad_threshold=vad_threshold,
                          vad_silence_ms=vad_silence_ms)
            history.write("realtime_ready", vad=vad_type, tool_count=len(router.tools))
            print(f"\n[5/5] 🎙️ Qwen Voice Agent 已就绪 | model={model} | 独立口令打断", flush=True)
            print(f"工具数：{len(router.tools)}（本地 + MCP）", flush=True)
            print("直接说话即可；AI 播放时说‘等等等等’（连续四个等）可打断；Ctrl+C 退出。\n", flush=True)

            detector_speech_active = asyncio.Event()
            assistant_response_active = asyncio.Event()
            pre_roll = deque(maxlen=8)
            current_utterance: list[bytes] = []
            utterance_started_during_playback = False
            last_utterance: list[bytes] = []
            last_utterance_was_interruptible = False
            pending_interrupt_audio: list[bytes] | None = None
            mic_send_lock = asyncio.Lock()

            def output_is_active() -> bool:
                    return (assistant_response_active.is_set() or audio.playing_event.is_set()
                            or not audio.play_q.empty())

            async def send_main_audio(chunks: list[bytes]):
                    async with mic_send_lock:
                        for chunk in chunks:
                            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(chunk).decode("ascii")}))

            async def submit_user_turn(chunks: list[bytes]):
                    if chunks:
                        await send_main_audio(chunks)
                        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                        await ws.send(json.dumps({"type": "response.create"}))

            async def send_audio():
                    while True:
                        data = await asyncio.to_thread(audio.read_mic)
                        pre_roll.append(data)
                        # During playback, route audio only to the interruption detector.
                        # If a playback utterance is in progress, keep routing it there
                        # until speech_stopped even if the assistant audio ends meanwhile.
                        detector_route = (output_is_active() or
                            (detector_speech_active.is_set() and utterance_started_during_playback))
                        if detector_route:
                            if detector_speech_active.is_set():
                                current_utterance.append(data)
                            await detector_ws.send(json.dumps({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(data).decode("ascii")}))
                        else:
                            # Outside playback, the main session's server VAD segments
                            # normal user turns; no interruption model audio is sent.
                            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(data).decode("ascii")}))

            async def recv_detector_events():
                    nonlocal current_utterance, last_utterance
                    nonlocal utterance_started_during_playback, last_utterance_was_interruptible
                    nonlocal pending_interrupt_audio
                    async for raw in detector_ws:
                        evt = json.loads(raw)
                        kind = evt.get("type", "")
                        if kind == "input_audio_buffer.speech_started":
                            # The detector only receives audio routed during playback,
                            # so every utterance it detects is an interruption candidate.
                            utterance_started_during_playback = True
                            current_utterance = list(pre_roll)
                            detector_speech_active.set()
                            LOG.info("独立检测器检测到语音起点：assistant_playing=%s",
                                     utterance_started_during_playback)
                        elif kind == "input_audio_buffer.speech_stopped":
                            detector_speech_active.clear()
                            last_utterance = current_utterance
                            last_utterance_was_interruptible = utterance_started_during_playback
                            current_utterance = []
                        elif kind in ("response.text.done", "response.output_text.done",
                                      "response.audio_transcript.done"):
                            decision = (evt.get("text") or evt.get("transcript") or "").strip().upper()
                            LOG.info("独立打断检测判定：%r", decision)
                            history.write("interrupt_detector_decision", decision=decision,
                                          during_playback=last_utterance_was_interruptible)
                            if (last_utterance_was_interruptible and output_is_active()
                                    and decision == "INTERRUPT" and last_utterance):
                                print("\n🎤（确认打断口令）", flush=True)
                                audio.interrupt_playback()
                                pending_interrupt_audio = list(last_utterance)
                                if assistant_response_active.is_set():
                                    await ws.send(json.dumps({"type": "response.cancel"}))
                                else:
                                    chunks = pending_interrupt_audio
                                    pending_interrupt_audio = None
                                    await submit_user_turn(chunks)
                            last_utterance_was_interruptible = False
                        elif kind == "error":
                            LOG.error("打断检测会话错误：%s", evt.get("error", {}))

            async def execute_tool(evt):
                name = evt.get("name", "")
                call_id = evt.get("call_id", "")
                try:
                    arguments = json.loads(evt.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("工具参数必须是 JSON object")
                    history.write("tool_call_started", tool=name, call_id=call_id, arguments=arguments)
                    print(f"\n🛠 调用工具：{name} {json.dumps(arguments, ensure_ascii=False)}")
                    result = await router.call(name, arguments)
                    output = json.dumps(result, ensure_ascii=False, default=str)
                    history.write("tool_call_finished", tool=name, call_id=call_id, result=result)
                except Exception as exc:
                    LOG.exception("工具执行失败")
                    history.write("tool_call_failed", tool=name, call_id=call_id, error=str(exc))
                    output = json.dumps({"error": str(exc)}, ensure_ascii=False)
                await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": call_id, "output": output}}))

            async def recv_events():
                    nonlocal pending_interrupt_audio
                    pending_tool_calls = []
                    async for raw in ws:
                        evt = json.loads(raw)
                        kind = evt.get("type", "")
                        if kind == "input_audio_buffer.speech_stopped":
                            # Main-session server VAD has committed a normal user turn.
                            if not assistant_response_active.is_set():
                                await ws.send(json.dumps({"type": "response.create"}))
                        elif kind == "response.audio.delta":
                            audio.enqueue_audio(base64.b64decode(evt["delta"]))
                        elif kind == "response.created":
                            assistant_response_active.set()
                        elif kind == "response.function_call_arguments.done":
                            pending_tool_calls.append(evt)
                        elif kind in ("conversation.item.input_audio_transcription.completed",
                                      "response.audio_transcript.done"):
                            label = "你" if kind.startswith("conversation.") else "AI"
                            transcript = evt.get("transcript", "")
                            history.write("user_transcript" if label == "你" else "assistant_transcript",
                                          transcript=transcript, source_event=kind)
                            print(f"\n[{label}] {transcript}", flush=True)
                        elif kind == "response.done":
                            assistant_response_active.clear()
                            status = evt.get("response", {}).get("status")
                            history.write("response_done", status=status,
                                          response_id=evt.get("response", {}).get("id"))
                            if status == "cancelled":
                                audio.interrupt_playback()
                            if pending_interrupt_audio is not None:
                                chunks = pending_interrupt_audio
                                pending_interrupt_audio = None
                                await submit_user_turn(chunks)
                            if pending_tool_calls:
                                calls = pending_tool_calls
                                pending_tool_calls = []
                                for call in calls:
                                    await execute_tool(call)
                                await ws.send(json.dumps({"type": "response.create",
                                    "response": {"modalities": ["audio", "text"]}}))
                        elif kind == "error":
                            LOG.error("服务端返回错误事件：%s", evt.get("error", {}))
                            history.write("server_error", error=evt.get("error", {}))
                            print("\n[服务端错误]", evt.get("error", {}), flush=True)
            await asyncio.gather(send_audio(), recv_detector_events(), recv_events())
    finally:
        LOG.info("正在释放音频和 MCP 资源…")
        if detector_ws is not None:
            await detector_ws.close()
        audio.close()
        await mcp_manager.close()
        history.write("session_end")
        LOG.info("对话历史已保存：%s", HISTORY_FILE)
        LOG.info("资源清理完成")


def configure_logging(verbose: bool = False) -> None:
    """Write rotating diagnostic logs to disk and useful status to the console."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s [%(threadName)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S"))
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console_handler)


def main():
    parser = argparse.ArgumentParser(description="Qwen Realtime 双工语音 Agent CLI")
    parser.add_argument("--mcp-config", default="mcp_servers.json",
                        help="MCP 配置文件路径（默认 mcp_servers.json）")
    parser.add_argument("--no-mcp", action="store_true", help="不加载 MCP 服务")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.no_mcp:
        args.mcp_config = None
    configure_logging(args.verbose)
    print("Qwen Voice Agent 正在启动…", flush=True)
    print(f"日志文件：{LOG_FILE}", flush=True)
    LOG.info("========== 程序启动 ==========")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\n再见！")
        LOG.info("用户请求退出")
    except Exception as exc:
        LOG.exception("程序发生未处理异常：%s", exc)
        print(f"\n启动/运行失败：{exc}\n请查看日志：{LOG_FILE}", file=sys.stderr, flush=True)
        sys.exit(1)
    finally:
        LOG.info("========== 程序结束 ==========")


if __name__ == "__main__":
    main()
