#!/usr/bin/env python3
"""VoiceClone Agent — single-file version for Agentverse hosted agents.

Merry Shipmas hackathon, Fetch.ai track: an agent on ASI:One that
turns a line of text into speech in a chosen character voice.

Paste this whole file into the Agentverse hosted-agent editor.
Dependencies: uagents + Python stdlib only (no local files).

Secrets / environment (never in code):
  ASI1_API_KEY       auto-injected by Agentverse hosted agents
  ASI1_BASE_URL      auto-injected, https://api.asi1.ai/v1
  ASICLOUD_API_KEY   fallback key if ASI1_API_KEY is absent
  ASICLOUD_BASE_URL  fallback base URL, default https://inference.asicloud.cudos.org/v1
  ASI_MODEL          optional, default asi1-mini
  GANYU_REF_URL      optional, public URL of a reference wav for 甘雨
  RAIDEN_REF_URL     optional, public URL of a reference wav for 雷电将军
  GANYU_REF_TEXT     optional, exact transcript of the 甘雨 reference clip
  RAIDEN_REF_TEXT    optional, exact transcript of the 雷电将军 reference clip

Commands in ASI:One chat:
  说：<一句话> / say: <text>     speak it in the current voice
  声音：甘雨 / 声音：雷电将军    switch preset voice
  anything else                  chat reply from the model

Voices: ganyu （甘雨） and raiden （雷电将军） only — game-character
presets. No real person's voice is offered by this public agent.

Audio delivery, honestly: ASI:One chat is text-only and a hosted
agent has nowhere to serve files from, so when synthesis succeeds
the reply contains the generated audio URL returned by the free
VoxCPM2 demo; when synthesis is unavailable (no reference audio
configured, demo busy/down, timeout) the agent degrades gracefully
and replies with the text plus a note instead of pretending.
"""

import json
import os
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    TextContent,
    chat_protocol_spec,
)

API_KEY = (
    os.getenv("ASI1_API_KEY")
    or os.getenv("ASICLOUD_API_KEY")
    or os.getenv("ASI_ONE_API_KEY")
)
BASE_URL = (
    os.getenv("ASI1_BASE_URL")
    or os.getenv("ASICLOUD_BASE_URL")
    or "https://inference.asicloud.cudos.org/v1"
).rstrip("/")
MODEL_NAME = os.getenv("ASI_MODEL", "asi1-mini")
HF_DEMO = "https://openbmb-voxcpm-demo.hf.space"
SYNTH_TIMEOUT = 120  # seconds; hosted handlers should not hang forever

VOICES = {
    "ganyu": {
        "label": "甘雨",
        "ref_url": os.getenv("GANYU_REF_URL", ""),
        "ref_text": os.getenv("GANYU_REF_TEXT", ""),
    },
    "raiden": {
        "label": "雷电将军",
        "ref_url": os.getenv("RAIDEN_REF_URL", ""),
        "ref_text": os.getenv("RAIDEN_REF_TEXT", ""),
    },
}
ALIASES = {
    "甘雨": "ganyu", "ganyu": "ganyu",
    "雷电将军": "raiden", "雷电": "raiden", "raiden": "raiden",
}

SYSTEM_PROMPT = (
    "你是「声音克隆小助手」，一个在 ASI:One 上的声音克隆 agent。"
    "用户发一段文字，你就用选定的声音把它读出来；用户也可以先选声音。"
    "回答要简短，先用中文。不知道怎么用时，告诉用户：发「说：你好呀」试试，"
    "发「声音：甘雨」或「声音：雷电将军」可以换声音。"
)

agent = Agent(
    name="voice_clone_agent",
    description=(
        "Chat me a line of text and I read it back in a cloned voice. "
        "Presets: Ganyu （甘雨）, Raiden Shogun （雷电将军）. "
        "Send 说：你好呀 to try, 声音：甘雨 to switch voice."
    ),
)
chat_proto = Protocol(spec=chat_protocol_spec)


def parse_command(text):
    """Return (kind, payload): kind in {'speak', 'voice', 'chat'}."""
    t = text.strip()
    for prefix in ("说：", "说:", "say:", "Say:"):
        if t.startswith(prefix):
            return "speak", t[len(prefix):].strip()
    for prefix in ("声音：", "声音:", "voice:", "Voice:"):
        if t.startswith(prefix):
            return "voice", t[len(prefix):].strip()
    return "chat", t


def chat_reply(history, user_text):
    """One model reply via the OpenAI-compatible ASI endpoint (stdlib)."""
    if not API_KEY:
        return (
            "我这边还没配好 API key，暂时只能处理声音命令，"
            "聊天回复等 key 配好就恢复。发「说：你好呀」试试声音吧。"
        )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-5:]:
        messages.append({"role": turn["role"], "content": turn["text"]})
    messages.append({"role": "user", "content": user_text})
    body = json.dumps({
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except Exception as exc:  # noqa: BLE001 - never crash the handler
        return f"聊天服务这会儿连不上（{type(exc).__name__}），等一会儿再试一次。"


def _http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def synthesize(text, voice):
    """Try the free VoxCPM2 HF demo. Returns (audio_url, error_or_None).

    Needs a public reference-audio URL for the voice (env-configured);
    without one, or on any demo failure/timeout, returns an error so
    the caller can degrade to a text reply.
    """
    cfg = VOICES.get(voice)
    if cfg is None:
        return None, f"unknown voice {voice!r}"
    if not cfg["ref_url"]:
        return None, "reference audio not configured for this voice"
    try:
        # 1) download reference clip
        with urllib.request.urlopen(cfg["ref_url"], timeout=30) as resp:
            ref_bytes = resp.read()
        # 2) upload it to the Gradio demo
        boundary = "----vox" + uuid.uuid4().hex
        body = (
            f"--{boundary}\r\n".encode()
            + b'Content-Disposition: form-data; name="files"; '
              b'filename="ref.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            + ref_bytes
            + f"\r\n--{boundary}--\r\n".encode()
        )
        req = urllib.request.Request(
            f"{HF_DEMO}/gradio_api/upload",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            uploaded = json.loads(resp.read().decode("utf-8"))
        ref_path = uploaded[0] if isinstance(uploaded, list) else uploaded
        # 3) queue the synthesis job (ultimate-clone mode).
        # Payload shape mirrors the verified local skill script
        # (voice-clone-tts/scripts/voxcpm_say.py).
        payload = {"data": [
            text,
            "",
            {"path": ref_path, "meta": {"_type": "gradio.FileData"}},
            True,
            cfg["ref_text"],
            2.0,
            False,
            True,
        ]}
        queued = _http_json(
            f"{HF_DEMO}/gradio_api/call/generate", payload, timeout=30
        )
        event_id = queued.get("event_id")
        if not event_id:
            return None, "synthesis queue rejected the job"
        # 4) read the result stream until complete or timeout
        req = urllib.request.Request(
            f"{HF_DEMO}/gradio_api/call/generate/{event_id}"
        )
        result = None
        with urllib.request.urlopen(req, timeout=SYNTH_TIMEOUT) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                if isinstance(event, list) and event:
                    result = event
        if not result:
            return None, "synthesis demo returned no result"
        first = result[0]
        if isinstance(first, dict) and first.get("url"):
            return first["url"], None
        if isinstance(first, dict) and first.get("path"):
            return f"{HF_DEMO}/gradio_api/file={first['path']}", None
        return None, "synthesis finished without audio"
    except Exception as exc:  # noqa: BLE001 - degrade, never crash
        return None, f"synthesis unavailable ({type(exc).__name__})"


def create_text_chat(text):
    return ChatMessage(
        timestamp=datetime.now(timezone.utc),
        msg_id=uuid.uuid4(),
        content=[TextContent(type="text", text=text)],
    )


@chat_proto.on_message(ChatMessage)
async def handle_chat_message(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(
        sender,
        ChatAcknowledgement(
            timestamp=datetime.now(timezone.utc),
            acknowledged_msg_id=msg.msg_id,
        ),
    )
    texts = [c.text for c in msg.content if isinstance(c, TextContent)]
    user_text = " ".join(texts).strip()
    if not user_text:
        await ctx.send(sender, create_text_chat(
            "你好，我是声音克隆小助手！发「说：你好呀」我就读给你听，"
            "发「声音：甘雨」或「声音：雷电将军」可以换声音。"))
        return

    state = ctx.storage.get("voice_state") or {}
    voice = state.get(sender, "ganyu")
    conversations = ctx.storage.get("conversations") or {}
    history = conversations.get(sender, [])

    kind, payload = parse_command(user_text)
    if kind == "voice":
        picked = ALIASES.get(payload.lower()) or ALIASES.get(payload)
        if picked in VOICES:
            state[sender] = picked
            ctx.storage.set("voice_state", state)
            reply = (f"换好啦，现在是「{VOICES[picked]['label']}」的声音。"
                     "发「说：你好呀」试试。")
        else:
            reply = (f"没有「{payload}」这个声音，可选："
                     "甘雨、雷电将军。")
    elif kind == "speak":
        if not payload:
            reply = "想让我说什么？发「说：」后面加上那句话。"
        else:
            ctx.logger.info(f"Synthesizing ({voice}): {payload[:40]}")
            audio_url, error = synthesize(payload, voice)
            label = VOICES[voice]["label"]
            if error:
                reply = (
                    f"「{label}」的声音这会儿没合成出来（{error}）。\n"
                    f"你想让我读的是：{payload}\n"
                    "等一会儿再发一次，或者先跟我聊天。"
                )
            else:
                reply = (
                    f"读好啦，用的是「{label}」的声音：{payload}\n"
                    f"音频链接：{audio_url}"
                )
    else:
        reply = chat_reply(history, user_text)

    history.append({"role": "user", "text": user_text})
    history.append({"role": "assistant", "text": reply})
    conversations[sender] = history[-10:]
    ctx.storage.set("conversations", conversations)
    await ctx.send(sender, create_text_chat(reply))


@chat_proto.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.info(
        f"Got acknowledgement from {sender} for {msg.acknowledged_msg_id}")


agent.include(chat_proto)

if __name__ == "__main__":
    agent.run()
