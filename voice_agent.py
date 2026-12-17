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
import re
import shutil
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


class UsageBilling:
    """Best-effort per-response billing from server-reported token usage."""
    # USD per million tokens. Defaults match the project's cn-beijing endpoint.
    PRICES = {
        "beijing": {"input_text": 0.212, "input_audio": 0.848,
                    "output_text": 0.636, "output_audio": 1.696},
        "singapore": {"input_text": 0.23, "input_audio": 0.93,
                      "output_text": 0.70, "output_audio": 1.87},
    }

    def __init__(self, region: str):
        self.region = region if region in self.PRICES else "beijing"
        self.prices = self.PRICES[self.region]
        self.main_total = 0.0
        self.detector_total = 0.0
        self.main_known = 0
        self.detector_known = 0
        self.previous_main = None

    @staticmethod
    def _number(obj, *keys):
        for key in keys:
            value = obj.get(key) if isinstance(obj, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
        return None

    def record(self, event: dict, channel: str) -> dict:
        response = event.get("response") or {}
        usage = response.get("usage") or event.get("usage") or {}
        if not isinstance(usage, dict) or not usage:
            result = {"available": False, "reason": "服务端未返回 usage"}
        else:
            inp = usage.get("input_token_details") or usage.get("input_tokens_details") or {}
            out = usage.get("output_token_details") or usage.get("output_tokens_details") or {}
            input_audio = self._number(inp, "audio_tokens", "input_audio_tokens")
            input_text = self._number(inp, "text_tokens", "input_text_tokens")
            output_audio = self._number(out, "audio_tokens", "output_audio_tokens")
            output_text = self._number(out, "text_tokens", "output_text_tokens")
            input_audio = input_audio if input_audio is not None else self._number(usage, "input_audio_tokens")
            input_text = input_text if input_text is not None else self._number(usage, "input_text_tokens")
            output_audio = output_audio if output_audio is not None else self._number(usage, "output_audio_tokens")
            output_text = output_text if output_text is not None else self._number(usage, "output_text_tokens")
            if all(v is not None for v in (input_audio, input_text, output_audio, output_text)):
                # The provider does not separately bill accompanying text when
                # a response contains audio output.
                billed_output = (output_audio * self.prices["output_audio"]
                                 if output_audio > 0 else output_text * self.prices["output_text"])
                cost = (input_audio * self.prices["input_audio"]
                        + input_text * self.prices["input_text"] + billed_output) / 1_000_000
                result = {"available": True, "input_audio_tokens": input_audio,
                          "input_text_tokens": input_text, "output_audio_tokens": output_audio,
                          "output_text_tokens": output_text, "total_tokens": self._number(usage, "total_tokens"),
                          "cost_usd": cost}
            else:
                result = {"available": False, "reason": "usage 缺少音频/文本分类明细",
                          "total_tokens": self._number(usage, "total_tokens")}

        if result["available"]:
            if channel == "main":
                self.main_total += result["cost_usd"]
                self.main_known += 1
                self.previous_main = result
            else:
                self.detector_total += result["cost_usd"]
                self.detector_known += 1
        elif channel == "main":
            self.previous_main = result
        return result

    def print_previous(self):
        previous = self.previous_main
        if previous is None:
            return
        print("\n┏━━ 上一轮模型费用 ━━━━━━━━━━━━━━", flush=True)
        if previous.get("available"):
            print("┃ 输入：音频 {input_audio_tokens:,} / 文本 {input_text_tokens:,} tokens".format(**previous), flush=True)
            print("┃ 输出：音频 {output_audio_tokens:,} / 文本 {output_text_tokens:,} tokens".format(**previous), flush=True)
            print("┃ 本轮：${:.8f} USD".format(previous["cost_usd"]), flush=True)
        else:
            print("┃ 本轮费用：暂不可计算（{}）".format(previous.get("reason", "无用量数据")), flush=True)
        known_total = self.main_total + self.detector_total
        print("┃ 主会话累计：${:.8f} USD（{} 轮有用量）".format(self.main_total, self.main_known), flush=True)
        print("┃ 打断检测累计：${:.8f} USD（{} 轮有用量）".format(self.detector_total, self.detector_known), flush=True)
        print("┃ 已统计合计：${:.8f} USD".format(known_total), flush=True)
        print("┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", flush=True)


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class FreeQuotaTracker:
    """Query remaining free-tier quota via `bl usage free --model <model>`."""

    def __init__(self, model: str, timeout: float = 15.0):
        self.model = model
        self.timeout = timeout
        self.bl_cmd = shutil.which("bl")
        self.enabled = False
        self.prefer_json = True

    @staticmethod
    def _clean_text(text: str) -> str:
        return _ANSI_ESCAPE_RE.sub("", text).strip()

    @staticmethod
    def _extract_error_detail(text: str, rc: int) -> str:
        lines = [
            ln.strip() for ln in text.splitlines()
            if ln.strip()
            and not re.match(r"^\(node:\d+\)\s+", ln.strip())
            and not ln.strip().startswith("(Use `node --trace-warnings")
        ]
        if not lines:
            return f"退出码 {rc}"
        first = lines[0]
        if first.startswith("{"):
            try:
                payload = json.loads(first)
                err = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])
            except json.JSONDecodeError:
                pass
        return first

    @staticmethod
    def _format_number(value: Any) -> str:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, float):
            return f"{int(value):,}" if value.is_integer() else f"{value:,.2f}"
        return str(value)

    async def _run_bl(self, extra_args: list[str]) -> tuple[int, str, str]:
        assert self.bl_cmd is not None
        # Strip PSModulePath so pwsh's PowerShell 7 module paths do not break
        # `bl`'s internal Windows PowerShell 5.1 ACL check.
        env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
        env["NO_COLOR"] = "1"
        proc = await asyncio.create_subprocess_exec(
            self.bl_cmd,
            "usage",
            "free",
            "--model",
            self.model,
            *extra_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=self.timeout
            )
        except BaseException:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
            raise
        stdout = self._clean_text(stdout_b.decode("utf-8", errors="replace"))
        stderr = self._clean_text(stderr_b.decode("utf-8", errors="replace"))
        return proc.returncode or 0, stdout, stderr

    def _parse_json_output(self, stdout: str) -> tuple[dict[str, Any] | None, str]:
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError:
            return None, "non_json"
        items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
        if not items:
            return None, "empty"
        target = next(
            (
                item for item in items
                if isinstance(item, dict)
                and str(item.get("model", "")).lower() == self.model.lower()
            ),
            items[0] if isinstance(items[0], dict) else None,
        )
        if not isinstance(target, dict):
            return None, "invalid"
        return target, "ok"

    def _parse_text_output(self, stdout: str) -> tuple[dict[str, Any] | None, str]:
        if not stdout:
            return None, "empty"
        lowered = stdout.lower()
        if "no free-tier quota found" in lowered or "未找到免费额度" in stdout:
            return None, "empty"
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if not lines:
            return None, "empty"
        for line in lines:
            if line.lower().startswith(("error:", "错误：", "错误:")):
                return None, line
        row_re = re.compile(
            rf"^{re.escape(self.model)}\s+\S+\s+([\d,]+)(?:\s*\(expired\))?\s+([\d,]+|-)\s+.*?(?:([\d.]+)%|expired|-)\s+(\S+)\s*$",
            re.IGNORECASE,
        )
        for line in lines:
            m = row_re.match(line)
            if m:
                rem = int(m.group(1).replace(",", ""))
                tot = int(m.group(2).replace(",", "")) if m.group(2) != "-" else None
                pct = float(m.group(3)) if m.group(3) else None
                stop_raw = m.group(4).upper()
                auto_stop: Any = True if stop_raw == "ON" else (False if stop_raw == "OFF" else None)
                return {
                    "model": self.model,
                    "remaining": rem,
                    "total": tot,
                    "remainingPercent": pct,
                    "autoStop": auto_stop,
                }, "ok"
        return {"model": self.model, "raw_lines": lines}, "ok"

    async def query(self) -> tuple[dict[str, Any] | None, str]:
        """Run `bl usage free --model <model>` and return (quota_info, reason)."""
        if not self.bl_cmd:
            return None, "未找到 bl 命令"

        if self.prefer_json:
            try:
                rc, stdout, stderr = await self._run_bl(["--output", "json"])
            except asyncio.TimeoutError:
                return None, f"命令执行超时（>{self.timeout:.0f}s）"
            except Exception as exc:
                return None, f"执行异常：{exc}"

            if rc == 0:
                if not stdout:
                    return None, "bl 无输出"
                info, status = self._parse_json_output(stdout)
                if status == "ok":
                    return info, "ok"
                if status == "empty":
                    return None, f"未查询到 {self.model} 的免费额度"
                if status == "non_json":
                    self.prefer_json = False
                    info, t_status = self._parse_text_output(stdout)
                    if t_status == "ok":
                        return info, "ok"
                    return None, (
                        f"未查询到 {self.model} 的免费额度"
                        if t_status == "empty"
                        else f"输出格式异常（{t_status}）"
                    )
                return None, "JSON 数据结构无效"

            err_text = stderr or stdout
            if rc == 2 or any(k in err_text.lower() for k in ("unknown flag", "unrecognized", "--output")):
                self.prefer_json = False
            else:
                return None, self._extract_error_detail(err_text, rc)

        try:
            rc, stdout, stderr = await self._run_bl([])
        except asyncio.TimeoutError:
            return None, f"命令执行超时（>{self.timeout:.0f}s）"
        except Exception as exc:
            return None, f"执行异常：{exc}"

        if rc != 0:
            return None, self._extract_error_detail(stderr or stdout, rc)

        info, status = self._parse_text_output(stdout)
        if status == "ok":
            return info, "ok"
        if status == "empty":
            return None, f"未查询到 {self.model} 的免费额度"
        return None, status

    async def check_startup(self) -> tuple[bool, str]:
        """Check at startup whether `bl usage free --model <model>` works."""
        info, reason = await self.query()
        if info is None:
            self.enabled = False
            return False, reason
        self.enabled = True
        return True, self.format_summary(info)

    def format_summary(self, info: dict[str, Any]) -> str:
        if "raw_lines" in info:
            return " | ".join(info["raw_lines"])
        rem = info.get("remaining")
        tot = info.get("total")
        pct = info.get("remainingPercent")
        parts = []
        if rem is not None and tot is not None:
            parts.append(f"剩余 {self._format_number(rem)} / {self._format_number(tot)}")
        elif rem is not None:
            parts.append(f"剩余 {self._format_number(rem)}")
        if pct is not None:
            parts.append(f"（{pct}%）")
        if info.get("expires"):
            parts.append(f"到期 {info['expires']}")
        return " ".join(parts) if parts else "已获取到额度信息"

    def print_quota(self, info: dict[str, Any]):
        print("\n┏━━ 模型免费剩余额度（bl）━━━━━━━━━━", flush=True)
        print(f"┃ 模型：{info.get('model') or self.model}", flush=True)
        if "raw_lines" in info:
            for line in info["raw_lines"]:
                print(f"┃ {line}", flush=True)
        else:
            rem = info.get("remaining")
            tot = info.get("total")
            pct = info.get("remainingPercent")
            if rem is not None and tot is not None:
                pct_str = f"（剩余 {pct}%）" if pct is not None else ""
                print(
                    f"┃ 剩余额度：{self._format_number(rem)} / {self._format_number(tot)}{pct_str}",
                    flush=True,
                )
            elif rem is not None:
                pct_str = f"（剩余 {pct}%）" if pct is not None else ""
                print(f"┃ 剩余额度：{self._format_number(rem)}{pct_str}", flush=True)
            elif pct is not None:
                print(f"┃ 剩余比例：{pct}%", flush=True)
            meta = []
            if info.get("expires"):
                meta.append(f"到期时间：{info['expires']}")
            auto_stop = info.get("autoStop")
            if auto_stop is True:
                meta.append("自动停止：ON")
            elif auto_stop is False:
                meta.append("自动停止：OFF")
            elif auto_stop == "unsupported":
                meta.append("自动停止：不支持")
            if meta:
                print("┃ " + " | ".join(meta), flush=True)
        print("┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━", flush=True)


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
    billing_region = os.getenv("QWEN_BILLING_REGION", "beijing").strip().lower()
    if billing_region not in UsageBilling.PRICES:
        LOG.warning("未知计费地域 %r，回退到北京价格", billing_region)
        billing_region = "beijing"
    billing = UsageBilling(billing_region)
    LOG.info("费用统计已启用：region=%s, currency=USD", billing_region)
    quota_tracker = FreeQuotaTracker(model)
    quota_ok, quota_msg = await quota_tracker.check_startup()
    if quota_ok:
        LOG.info("免费额度查询已启用：model=%s, %s", model, quota_msg)
        print(f"免费额度查询已启用（{model}）：{quota_msg}", flush=True)
    else:
        LOG.info("免费额度查询未启用（%s），将跳过余额打印", quota_msg)
        print(f"免费额度查询未启用（{quota_msg}），将跳过余额打印。", flush=True)
    headers = {"Authorization": f"Bearer {api_key}"}
    detector_ws = None
    stop_reason: str | None = None
    prev_sigint = None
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
                # The main session handles ordinary user turns with server VAD,
                # which automatically commits audio and creates a response on
                # speech_stopped. The separate detector only receives mic audio
                # during playback.
                "turn_detection": {"type": "server_vad", "threshold": vad_threshold,
                                   "silence_duration_ms": vad_silence_ms},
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
            print("直接说话即可；AI 播放时说‘等等等等’（连续四个等）可打断；Ctrl+B 退出（Ctrl+C 也可尝试）。\n", flush=True)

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
                        # Main session uses server_vad, which auto-commits and
                        # creates a response once speech_stopped is detected.
                        await send_main_audio(chunks)

            async def send_audio():
                    while not audio.stop_event.is_set():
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
                            async with mic_send_lock:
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
                        elif kind == "response.done":
                            usage_result = billing.record(evt, "detector")
                            history.write("billing_usage", channel="interrupt_detector",
                                          response_id=(evt.get("response") or {}).get("id"),
                                          usage=usage_result,
                                          server_usage=(evt.get("response") or {}).get("usage") or evt.get("usage"),
                                          cumulative_usd=billing.detector_total)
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
                    continuing_after_tools = False
                    async for raw in ws:
                        evt = json.loads(raw)
                        kind = evt.get("type", "")
                        if kind == "response.audio.delta":
                            audio.enqueue_audio(base64.b64decode(evt["delta"]))
                        elif kind == "response.created":
                            if continuing_after_tools:
                                continuing_after_tools = False
                            else:
                                if billing.previous_main is not None and quota_tracker.enabled:
                                    quota_info, quota_err = await quota_tracker.query()
                                    if quota_info is not None:
                                        quota_tracker.print_quota(quota_info)
                                    else:
                                        LOG.warning("查询免费剩余额度失败：%s", quota_err)
                                        print(f"\n[免费额度] 查询失败：{quota_err}", flush=True)
                                billing.print_previous()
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
                            usage_result = billing.record(evt, "main")
                            history.write("response_done", status=status,
                                          response_id=evt.get("response", {}).get("id"),
                                          usage=usage_result)
                            history.write("billing_usage", channel="main",
                                          response_id=(evt.get("response") or {}).get("id"),
                                          usage=usage_result,
                                          server_usage=(evt.get("response") or {}).get("usage") or evt.get("usage"),
                                          cumulative_usd=billing.main_total,
                                          detector_cumulative_usd=billing.detector_total)
                            if status == "cancelled":
                                audio.interrupt_playback()
                                pending_tool_calls.clear()
                            if pending_interrupt_audio is not None:
                                chunks = pending_interrupt_audio
                                pending_interrupt_audio = None
                                pending_tool_calls.clear()
                                await submit_user_turn(chunks)
                            elif pending_tool_calls:
                                continuing_after_tools = True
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
            # Windows Terminal usually forwards Ctrl+B as '\x02' (and some
            # console modes forward Ctrl+C as '\x03' instead of SIGINT). Listen
            # on a daemon thread AND intercept SIGINT so a blocked microphone
            # read in asyncio.to_thread() never prevents graceful shutdown.
            keyboard_stop = asyncio.Event()
            keyboard_done = threading.Event()
            stop_requested = threading.Event()
            loop = asyncio.get_running_loop()
            main_task = asyncio.current_task()

            def request_stop(reason: str):
                nonlocal stop_reason
                if not stop_requested.is_set():
                    stop_requested.set()
                    stop_reason = reason
                    print(f"\n收到 {reason}，正在安全退出…", flush=True)
                    loop.call_soon_threadsafe(keyboard_stop.set)

            if threading.current_thread() is threading.main_thread():
                prev_sigint = signal.getsignal(signal.SIGINT)

                def handle_sigint(signum, frame):
                    if not stop_requested.is_set():
                        request_stop("Ctrl+C")
                        return
                    # Second Ctrl+C forces immediate interruption.
                    signal.signal(signal.SIGINT, prev_sigint)
                    raise KeyboardInterrupt()

                signal.signal(signal.SIGINT, handle_sigint)

            def watch_keyboard():
                try:
                    import msvcrt
                    while not keyboard_done.is_set():
                        if msvcrt.kbhit():
                            ch = msvcrt.getwch()
                            if ch == "\x02":
                                request_stop("Ctrl+B")
                                return
                            if ch == "\x03":
                                if not stop_requested.is_set():
                                    request_stop("Ctrl+C")
                                else:
                                    if main_task is not None:
                                        loop.call_soon_threadsafe(main_task.cancel)
                                    return
                        time.sleep(0.04)
                except Exception:
                    LOG.exception("键盘退出监听失败")

            keyboard_thread = threading.Thread(
                target=watch_keyboard, name="ctrl-exit-listener", daemon=True)
            keyboard_thread.start()
            workers = [
                asyncio.create_task(send_audio(), name="microphone_sender"),
                asyncio.create_task(recv_detector_events(), name="interrupt_receiver"),
                asyncio.create_task(recv_events(), name="main_receiver"),
            ]
            stop_task = asyncio.create_task(keyboard_stop.wait(), name="keyboard_stop")

            async def cancel_tasks(tasks: list[asyncio.Task]):
                pending_tasks = [t for t in tasks if not t.done()]
                for task in pending_tasks:
                    task.cancel()
                if pending_tasks:
                    try:
                        await asyncio.wait_for(
                            asyncio.gather(*pending_tasks, return_exceptions=True),
                            timeout=2)
                    except asyncio.TimeoutError:
                        LOG.warning("等待后台任务结束超时，继续清理")

            try:
                done, pending = await asyncio.wait(
                    [*workers, stop_task], return_when=asyncio.FIRST_COMPLETED)
                if stop_task in done:
                    await cancel_tasks(workers)
                else:
                    # A worker ending means audio capture or a websocket receiver
                    # has stopped. Do not gather forever while the remaining
                    # microphone task keeps running; surface the real failure.
                    ended = [task for task in done if task in workers]
                    await cancel_tasks([task for task in pending if task in workers])
                    for task in ended:
                        if task.cancelled():
                            continue
                        error = task.exception()
                        if error is not None:
                            raise RuntimeError(
                                f"后台任务 {task.get_name()} 意外失败：{error}"
                            ) from error
                        raise RuntimeError(
                            f"后台任务 {task.get_name()} 意外结束，语音服务已停止"
                        )
            finally:
                keyboard_done.set()
                await cancel_tasks([stop_task, *workers])
    finally:
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        LOG.info("正在释放音频和 MCP 资源…")
        if detector_ws is not None:
            print("[退出] 正在关闭打断检测 WebSocket…", flush=True)
            try:
                await asyncio.wait_for(detector_ws.close(), timeout=8)
                print("[退出] 打断检测 WebSocket 已关闭。", flush=True)
            except Exception:
                LOG.exception("关闭打断检测 WebSocket 失败/超时")
                print("[退出] 关闭打断检测 WebSocket 遇到问题，继续清理。", flush=True)
        print("[退出] 正在关闭音频设备…", flush=True)
        try:
            audio.close()
            print("[退出] 音频设备已关闭。", flush=True)
        except Exception:
            LOG.exception("关闭音频设备失败")
            print("[退出] 音频设备关闭遇到问题，继续清理。", flush=True)
        print("[退出] 正在关闭 MCP 服务…", flush=True)
        try:
            # Close in the same task that entered stdio_client's AnyIO cancel scope.
            await mcp_manager.close()
            print("[退出] MCP 服务已关闭。", flush=True)
        except Exception:
            LOG.exception("关闭 MCP 服务失败")
            print("[退出] MCP 清理遇到问题，继续结束。", flush=True)
        try:
            history.write("session_end")
            LOG.info("对话历史已保存：%s", HISTORY_FILE)
        except Exception:
            LOG.exception("写入 session_end 失败")
        LOG.info("资源清理流程结束")
        print("[退出] 清理流程结束。", flush=True)
    if stop_reason is not None:
        raise KeyboardInterrupt()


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
