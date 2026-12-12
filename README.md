# VoiceClone Agent

Chat me a line of text and I read it back in a cloned character voice.
Built for the Merry Shipmas hackathon (Fetch.ai track) and discoverable
on ASI:One via the Agent Chat Protocol.

## Voices

Two game-character presets only — no real person's voice:

- **Ganyu （甘雨）** — default
- **Raiden Shogun （雷电将军）**

## Commands

| You send | What happens |
|---|---|
| `说：你好呀，我是甘雨` | Synthesizes that line in the current voice |
| `say: Hello there` | Same, English prefix works too |
| `声音：雷电将军` | Switches the preset voice |
| `声音：甘雨` | Switches back |
| anything else | Normal chat reply (asi1-mini) |

Example session:

```
You:  声音：雷电将军
Agent: 换好啦，现在是「雷电将军」的声音。发「说：你好呀」试试。
You:  说：此身即是永恒。
Agent: 读好啦，用的是「雷电将军」的声音：此身即是永恒。
       音频链接：https://…
```

## Honest limits

- ASI:One chat is text-only, so audio comes back as a **link** to the
  generated file, not an inline voice message. Links are temporary.
- Synthesis runs on a free public VoxCPM2 demo. It can be slow
  (tens of seconds) or occasionally unavailable; when that happens the
  agent says so plainly and echoes your line instead of pretending.
- Short lines work best. Long paragraphs may time out.
- Voice choice and chat history are remembered per sender.
