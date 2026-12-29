# RecentHer

[English](README.md) | [中文](README.zh-CN.md)

RecentHer distills a person from two-person or group chat logs and lets you chat directly with the resulting persona. It goes beyond names, jobs, and catchphrases: it learns a detailed persona contour, psychological boundaries, an emotion model, speech style, sticker habits, and shared memories with a timeline and human-like forgetting.

The interface uses a minimal black, blue, and white palette with black as the primary tone. It keeps only the core workspace, supports one-click Chinese / English switching, and credits George Wang in the footer.

## Core Features

- **Choose who to distill**: After parsing, RecentHer lists all participants. Distill one person, both people, or everyone; each participant gets an independent profile, psychology model, memory set, and chat session.
- **17-point persona contour**: Name / form of address, gender, age, identity, occupation, location, education, family, relationship status, sexual orientation, personality, hobbies, lifestyle, daily routine, values, social style, and emotion patterns / triggers. Every point includes details, source evidence, confidence, and user editing.
- **Detailed psychology model**: Drawing on attachment theory, defense mechanisms, and Jungian cognitive functions (Ni/Ne/Si/Se/Ti/Te/Fi/Fe), RecentHer builds dimensions such as attachment style, cognitive style, emotion regulation, defense mechanisms, intimacy boundaries, conflict response, stress response, trust pacing, core needs, and core fears. Roleplay hard rules prevent psychological inconsistencies such as an avoidant persona suddenly making a grand romantic confession.
- **Globally calibrated Jungian functions**: The eight function scores are calibrated together across the whole profile, distinguishing function preferences, function stacks, and type tendencies. An editable overall assessment is included as roleplay guidance.
- **Continuous five-emotion mode**: Tracks happy, sad, angry, excited, and calm as continuous 0–1 dimensions with learned triggers, similar-cause associations, expression habits, silence tendencies, and recovery conditions. Ordinary turns change scores in small steps while major events may create a larger jump; close scores count as calm. Reply length follows emotion and topic instead of being capped by the average message length.
- **Sample-size and confidence checks**: At least 1,000 valid messages are recommended by default. Small samples trigger warnings in parsing, analysis, profile views, and the UI, and automatically reduce confidence. Confidence is broken down into sample size, noise ratio, evidence support, raw score, and adjusted score.
- **Typo and gibberish filtering**: Parsing detects keyboard mash, repeated keys, accidental single keys, accidental symbols, meaningless letter strings, and encoding noise. High-confidence noise is ignored and counted. In chat, suspected typos are ignored without calling the model or entering conversation history.
- **Timeline and emotional memory**: Shared events, promises, preferences, facts, and inside jokes carry timestamps, relative time, emotion labels, and intensity. RecentHer also tracks emotional peaks, recent chat records, and average memory retention.
- **Human-like forgetting**: Retention is computed from age, emotional intensity, and importance. Older memories become vague in prompts, so the persona remembers only the gist instead of reciting old details.
- **Daily / weekly / monthly memory hierarchy**: Each day gets an emotion score, memory-worthiness score, weekly importance, and monthly importance. RecentHer summarizes the most important weekly and monthly events and keeps a one-line “first impression” for each of the last 21 days. Asking “What happened last week / last month / in the last three weeks / on a certain day?” pulls the corresponding date and key event.
- **Incremental daily distillation and time-isolated Reacts**: Each day is processed in order to determine emotion level, whether content should be remembered, and whether valid persona or emotion-trigger clues appeared. Each day gets a React based only on memory available up to that day. Future messages never leak into past Reacts. A final full rescan updates the long-term profile and memories.
- **Time awareness**: Distillation, daily Reacts, and chat prompts include today's date, weekday, and the latest chat time so the persona has a realistic sense of time.
- **Speech and sticker habits**: Extracts tone tags, sentence length and patterns, punctuation habits, laughter style, catchphrases, frequent phrases, representative quotes, Unicode emoji, bracket emoji, kaomoji, animated stickers, and sticker triggers.
- **Chat immediately after distillation**: The chat workspace opens by default after distillation. Quick tabs switch between Persona, Psychology, Memories, and Daily Distillation. Chat injects the profile, psychological boundaries, speech style, current emotion state, and relevant memories.
- **Editing with instant sync**: Edit the overview, all 17 contour points, psychological dimensions, Jungian scores, overall Jungian assessment, consistency rules, and memories. Changes rebuild prompts and sync to existing chat sessions immediately.
- **Multiple AI channels with AI-first default**: Configure OpenAI-compatible APIs, Anthropic, Gemini, or local Ollama in YAML. `default_channel: auto` prefers the first configured non-local AI channel and falls back to local rules only when no AI channel is available. Failed or invalid AI responses also fall back to local rules with an explanation in the UI.

## Quick Start

Requirements: Python 3.10+ and `PyYAML`. The frontend `dist` is prebuilt, so Node.js is only needed when modifying frontend source.

```bash
cd /path/to/RecentHer

# First run: create the local configuration from the key-free template
cp config/api.example.yaml config/api.yaml

# Start the local web server (default port 8765)
bash scripts/dev.sh

# Or run directly
python3 -m recenther serve --config config/api.yaml --open
```

Open `http://127.0.0.1:8765`. `scripts/dev.sh` also creates `config/api.yaml` from the template automatically when it is missing. The legacy `python3 -m persona_distiller` entry point and `persona-distiller` command remain compatible.

### Configure DeepSeek or Another AI Channel

No real API key is stored in this repository. Inject keys through environment variables:

```bash
export DEEPSEEK_API_KEY="your DeepSeek key"
export OPENAI_API_KEY="your OpenAI key"
export ANTHROPIC_API_KEY="your Anthropic key"
export GEMINI_API_KEY="your Gemini key"

# Check channel readiness (never prints the key)
python3 -m recenther channels --config config/api.yaml

# Start the server
python3 -m recenther serve --config config/api.yaml
```

The default channel is `auto`: whenever an AI key is configured, RecentHer prefers that AI channel (for example DeepSeek). It falls back to `local` rules only when no AI channel is available. Local rules produce a structured offline profile but cannot generate free-form chat.

## Usage Workflow

1. **Import chat logs**: Drag and drop, choose a file, or paste text. Media placeholders, images, and stickers are supported.
2. **Review parsing results**: Check the detected format, encoding, participants, message count, sample threshold, ignored typo / noise count, and preview.
3. **Select targets**: Choose any participants, or use quick buttons for Only one person / Select all / Clear.
4. **Select an AI channel**: RecentHer prefers a configured AI channel by default. You can switch to another model or local rules for offline profiling at any time.
5. **Start distillation**: RecentHer runs daily incremental distillation, emotion and memory learning, time-isolated Reacts, a final full rescan, and final profile generation.
6. **Chat directly**: The chat workspace opens after distillation. Each message carries the persona contour, psychological boundaries, speech style, time context, relevant memories, and current emotion state.
7. **Control emotion mode**: Toggle Emotion Mode in the chat header. When enabled, the persona moves continuously among happy, sad, angry, excited, and calm, and may temporarily not reply when emotions run high. When disabled, the persona stays calm and replies normally.
8. **Review and edit**: Switch among Persona, Psychology, Memories, and Daily Distillation. Click Edit to change contour points, psychological dimensions, Jungian scores, rules, and memories.
9. **Export**: Export Markdown, YAML, or JSON. Exported filenames start with `recenther-`.

## Sample Size, Noise Filtering, and Confidence

### Sample-Size Check

The default setting in `config/api.yaml` is:

```yaml
app:
  min_sample_messages: 1000
```

- If the valid message count is below the threshold, parsing returns `sample_low: true`, and analysis and the profile UI show a low-sample warning.
- Confidence is not silently ignored. `confidence_factors` records `sample_size`, `chat_sample_size`, `sample_threshold`, `sample_factor`, `quality_factor`, `noise_ratio`, `supported_attributes`, `raw_score`, and `adjusted_score`.
- Smaller samples lower `sample_factor` and therefore the final confidence. Higher noise ratios also lower `quality_factor`.

### Typo and Gibberish Filtering

The parser ignores high-confidence keyboard mash, repeated keys, accidental single keys, accidental symbols, meaningless letter strings, and encoding noise while protecting valid short messages such as `ok`, `哈哈`, and `[动画表情]`. Ignored messages do not count as valid samples and are excluded from persona analysis.

Parsing responses expose:

- `ignored_noise_count`: number of ignored messages.
- `ignored_noise_examples`: up to five examples with speaker, content, and reason.

If a chat input looks like a typo, the API returns `ignored_input: true` and `did_reply: false`. The UI shows the reason and does not add the input to history or call the LLM.

## Emotion Mode

Emotion Mode is part of the psychological model, not a fixed reply template:

- **Continuous five-emotion model**: Happy, sad, angry, excited, and calm, each with an explainable 0–1 score and triggers. Close scores or small overall movement are classified as calm.
- **Quantified continuity**: Ordinary turns usually add about 0.05–0.30, with a regular per-turn cap near 0.24 and an escalation cap near 0.34. Only major events such as a breakup, betrayal, or major good news can jump by up to about 0.55. Without new triggers, emotions decay gradually and fade further over time.
- **Rises and decreases**: Being ignored, rushed, dismissed, having boundaries crossed, or broken trust raises anger or sadness. Good news and shared anticipation raise excitement. Care, reassurance, and playful exchanges raise happiness. Apologies, explanations, and steady comfort lower negative emotions.
- **Reply length follows emotion**: The average message length is only a baseline, not a per-turn limit. Simple replies can be short, while excitement, trust, explanations, or strong emotion can naturally produce longer messages.
- **Daily learning**: Daily distillation emits `emotion_triggers_learned` and `emotion_events`, learns that day's triggers, and merges them into the long-term emotion profile.
- **Similar-cause associations**: Beyond literal keywords, RecentHer matches similar situations such as boundary violations, being ignored, being rushed, or broken trust instead of relying only on exact terms.
- **Real reactions**: With `emotion_mode` enabled, the persona may become cold, reply briefly, delay, or temporarily stop replying. The server returns `did_reply: false` and writes a `silent: true` assistant placeholder in history; the UI displays “暂时没有回复” / no reply yet.
- **Persistence and recovery**: Emotions persist across turns and do not disappear just because the user asks again. Apologies, explanations, comfort, or giving space gradually reduce intensity.
- **Cross-dimensional influence**: The emotion profile affects persona traits, psychological consistency rules, memory-worthiness decisions, daily Reacts, and chat prompts.
- **Can be disabled**: Sending `emotion_mode: false` disables emotional simulation, resets to calm, and replies normally.

## Memory and Time System

- **Full timeline**: Every memory includes `timestamp`, `date`, `age_days`, `relative_time`, `emotion`, `emotion_score`, `importance`, `retention`, `memory_clarity`, `is_recent`, and `is_emotional_peak`.
- **Emotional peaks and recent records**: Emotional peaks and recent chat records are tracked separately with their timestamps.
- **Daily / weekly / monthly hierarchy**: Each day calculates emotion level, memory worthiness, weekly importance, and monthly importance. Weekly and monthly summaries retain the most important events.
- **Three-week first impressions**: Each of the last 21 days keeps a one-line first impression for quick recall of recent events.
- **Time-isolated daily Reacts**: A day's React uses only memory available up to that day; future messages never leak into earlier Reacts.
- **Full rescan**: After sequential daily distillation, the full record is scanned again to update the final profile, memory hierarchy, and long-term patterns.
- **Forgetting decay**: Older memories become vaguer in prompts; the persona keeps the gist instead of reciting old details.

## Supported Chat Formats

| Type | Typical Format | Support |
| --- | --- | --- |
| WeChat / QQ text | `2025-01-01 12:00:00 Alice` followed by message lines; `Alice(12345)` suffix | Multiline blocks, inline messages, normalized timestamps |
| Generic text | `Alice: hello`, `Alice：hello`, `[2025-01-01 12:00:00] Alice: hello` | Two-person chats without timestamps |
| WhatsApp | `[12/31/23, 10:30:22 PM] Alice: hi` | AM/PM parsing |
| CSV / TSV | `time,sender,content` or localized headers | Delimiter and header detection; GBK / GB18030 |
| JSON | Telegram, Discord, `messages/chat/data/records` arrays | String or segmented text, photo, sticker |
| JSONL / NDJSON | One message object per line | Common sender / content aliases |
| HTML | Exported chat tables | Strips scripts, styles, and tags; converts table rows |
| XML | `<message>` / `<msg>` / `<record>` nodes | Attribute-style SMS backups |
| QQ CQ codes | `[CQ:image,...]`, `[CQ:face,...]`, `[CQ:mface,...]` | Converted to `[图片]` / `[表情]` / `[动画表情]` |

Common media placeholders are categorized as `[图片]` / `[照片]`, `[动画表情]` / `[贴纸]`, `[表情]`, `[语音]`, `[视频]`, `[文件]`, plus bracket emoji such as `[捂脸]` and `[旺柴]`.

Minimal generic formats:

```text
2025-01-01 12:00:00 Alice
Hello
```

```text
Alice: Hello
Bob: Hi there
```

Or JSON:

```json
{
  "messages": [
    {"sender": "Alice", "time": "2025-01-01 12:00:00", "content": "Hello"},
    {"sender": "Bob", "time": "2025-01-01 12:01:00", "content": "Hi there"}
  ]
}
```

## AI Channel Configuration

The repository ships only the key-free template `config/api.example.yaml`. The local file `config/api.yaml` is ignored by Git and will not be uploaded to GitHub. Copy the template first with `cp config/api.example.yaml config/api.yaml`. Prefer `api_key_env` so keys come from environment variables; never place real keys in a file that will be committed.

```yaml
app:
  host: 127.0.0.1
  port: 8765
  default_channel: auto
  max_file_mb: 30
  min_sample_messages: 1000

llm:
  max_context_chars: 32000
  temperature: 0.2
  chat_temperature: 0.85
  chat_history_messages: 24
  chat_history_chars: 12000
  daily_react_max_days: 31
  max_tokens: 4096
  timeout_seconds: 90

channels:
  local:
    type: heuristic
    label: Local rules (no API)
    model: rule-based

  deepseek:
    type: openai_compatible
    label: DeepSeek
    base_url: https://api.deepseek.com/v1
    model: deepseek-chat
    daily_react: true
    api_key_env: DEEPSEEK_API_KEY
    api_key_required: true
```

Common fields:

| Field | Description |
| --- | --- |
| `type` | `heuristic`, `openai_compatible`, `anthropic`, or `gemini` |
| `base_url` | API base URL; OpenAI-compatible channels append `/chat/completions` |
| `model` | Model name |
| `api_key_env` | Environment variable holding the API key; takes precedence over `api_key` |
| `api_key` | Inline value or `${ENV_NAME}` expansion; avoid committing real values |
| `api_key_required` | Set to `false` for local services without keys |
| `api_key_header` / `api_key_prefix` | Custom authentication header and prefix |
| `headers` / `extra_body` | Extra HTTP headers and request JSON fields |
| `temperature` / `max_tokens` / `timeout_seconds` | Per-channel overrides |
| `max_context_chars` | Per-channel context budget, default 32000 characters |
| `chat_temperature` | Chat sampling temperature, default 0.85 |
| `chat_history_messages` / `chat_history_chars` | Recent chat history budget |
| `daily_react` | Enable AI-generated time-isolated daily Reacts |
| `daily_react_max_days` | Maximum days using AI Reacts, default 31 |

## CLI

```bash
# Start the web server (default command)
python3 -m recenther serve --config config/api.yaml --host 127.0.0.1 --port 8765

# Distill one speaker directly
python3 -m recenther distill data/samples/chat_demo.txt \
  --speaker 陈默 --channel local --format md -o /tmp/chenmo.md

# Distill all participants
python3 -m recenther distill data/samples/chat_demo.txt \
  --all --channel local --format yaml -o /tmp/personas.yaml

# Check channel status
python3 -m recenther channels --config config/api.yaml

# Show version
python3 -m recenther --version
```

Without `--speaker` or `--all`, the command lists available participants and requires an explicit choice. The legacy `python3 -m persona_distiller` command remains supported.

## HTTP API

The server listens on `127.0.0.1:8765` by default.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check; returns `name: "RecentHer"` and version |
| `GET` | `/api/channels` | Channel list, default channel, readiness (never returns keys) |
| `GET` | `/api/sample` | Built-in sample chat |
| `POST` | `/api/parse` | Parse raw bytes or JSON `{content}` / `{content_base64, filename}` |
| `POST` | `/api/analyze` | Distill: `{parse_id, speakers, channel}` |
| `POST` | `/api/chat/session` | Create session: `{analysis_id, speaker, channel?, emotion_mode?}` |
| `POST` | `/api/chat` | Chat with `message` and `emotion_mode`; returns reply, emotion, silence, and ignore state |
| `POST` | `/api/profile/update` | Edit persona, psychology, Jungian assessment, and memories |
| `POST` | `/api/export` | Export `md`, `yaml`, or `json` |

### Parsing and Analysis Fields

`/api/parse` returns `sample_size`, `sample_threshold`, `sample_low`, `ignored_noise_count`, `ignored_noise_examples`, `warnings`, and related fields.

`/api/analyze` returns `meta` with `sample_size`, `sample_threshold`, `sample_low`, `ignored_noise_count`, and `warnings`. Each `profile` includes `confidence_factors`, `emotion_profile`, `psychology`, and hierarchical memories. In `daily_distillation`, each day includes `emotion_events`, `emotion_triggers_learned`, `memory_worthiness`, `remember`, `week_importance`, `month_importance`, `first_impression`, `reaction`, and `memory_cutoff`.

### Chat Fields

Request example:

```json
{
  "analysis_id": "analysis_id returned above",
  "speaker": "陈默",
  "channel": "deepseek",
  "message": "Do you remember what we planned last week?",
  "emotion_mode": true
}
```

Key response fields:

| Field | Description |
| --- | --- |
| `reply` | Persona reply; empty when silent |
| `did_reply` | Whether a reply was generated; may be `false` in emotion mode |
| `emotion_mode` | Whether emotion mode is enabled for the session |
| `emotion_state` | Current emotion, intensity, cause, similar causes, trigger time, recovery, and next behavior |
| `emotion_intensity` / `emotion_reason` | Current emotion summary for UI display |
| `next_behavior` | Current behavioral tendency, such as ignoring a typo or withholding a reply |
| `ignored_input` / `ignored_reason` | Whether input was ignored as a typo and why |
| `history` | Full history; silent replies contain an assistant placeholder with `silent: true` |

### Example Requests

```bash
# Parse
curl -s -X POST "http://127.0.0.1:8765/api/parse?filename=demo.txt" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @data/samples/chat_demo.txt

# Distill
curl -s -X POST "http://127.0.0.1:8765/api/analyze" \
  -H "Content-Type: application/json" \
  -d '{"parse_id":"parse_id returned above","speakers":["陈默","林夏"],"channel":"local"}'

# Chat with emotion mode enabled
curl -s -X POST "http://127.0.0.1:8765/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"analysis_id returned above","speaker":"陈默","channel":"deepseek","message":"Why are you ignoring me again?","emotion_mode":true}'

# Edit one contour point and sync to chat
curl -s -X POST "http://127.0.0.1:8765/api/profile/update" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"analysis_id returned above","speaker":"陈默","attribute_key":"hobbies","value":"Photography, hiking","details":["Likes hiking with a camera on weekends"],"confidence":0.9}'

# Edit psychology, Jungian assessment, and consistency rules
curl -s -X POST "http://127.0.0.1:8765/api/profile/update" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"analysis_id returned above","speaker":"陈默","psychology_updates":[{"psychology_key":"attachment_style","value":"Avoidant-leaning","confidence":0.9,"details":["Withdraws when relationship questions get intense; do not suddenly confess deeply"]}],"jungian_evaluation":{"value":"Overall introverted judging and introverted intuition","summary":"Evidence comes from recovery through solitude, abstract expression, and withdrawal under relational pressure."},"roleplay_rules":["Keep distance and leave blanks when relationship questions intensify; never switch to grand romantic confession."]}'

# Add a shared memory
curl -s -X POST "http://127.0.0.1:8765/api/profile/update" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"analysis_id returned above","speaker":"陈默","new_memories":[{"title":"Watching the sea","summary":"Agreed to watch the sunset by the sea this weekend.","timestamp":"2025-03-10 20:00:00","emotion":"happy","emotion_score":0.9,"importance":0.95,"shared":true}]}'
```

## Profile and Inference Boundaries

Local rules scan explicit self-descriptions and verifiable statistics; AI channels perform semantic synthesis on top and must provide evidence. Sensitive fields are conservative:

- Gender, age, and sexual orientation are filled only with explicit self-disclosure or very direct evidence; otherwise they remain “not explicitly mentioned”.
- Sexual orientation is never guessed from jokes, stickers, interacting partners, nicknames, or tone.
- Family, personality, and hobbies may be inferred, but confidence is reduced and wording uses “possibly / tends to”.
- Sensitive AI outputs without evidence fall back to local results or “not explicitly mentioned”.
- Emotion patterns and Jungian functions are explainable tendencies, not clinical diagnoses.

## Project Structure

```text
RecentHer/
├── config/
│   ├── api.example.yaml            # Committable key-free configuration template
│   └── api.yaml                    # Local configuration (ignored, never committed)
├── data/samples/chat_demo.txt      # Built-in two-person sample chat
├── LICENSE                         # Full Apache License 2.0 text
├── NOTICE                          # Copyright and attribution notice
├── recenther/                      # RecentHer package entry point
├── persona_distiller/
│   ├── parsers.py                  # Multi-format parsing, encoding, noise filtering hook
│   ├── noise.py                    # Keyboard mash, accidental input, gibberish detection
│   ├── emotion.py                  # Five-emotion profile, triggers and live state
│   ├── features.py                 # Persona, psychology, Jungian functions, memory, prompts
│   ├── daily.py                    # Incremental daily distillation, isolated Reacts, rescan
│   ├── analyzer.py                 # AI prompts, sampling, parallel merge and fallback
│   ├── chat.py                     # Chat channels, memory recall, history trimming
│   ├── llm.py                      # OpenAI-compatible / Anthropic / Gemini clients
│   ├── exporter.py                 # Markdown / YAML / JSON export
│   ├── server.py                   # HTTP API and static serving
│   └── cli.py                      # Command-line entry point
├── frontend/
│   ├── index.html
│   ├── styles.css                  # Minimal black / blue / white theme
│   ├── src/main.ts                 # Frontend interactions
│   ├── src/i18n.ts                 # Chinese / English UI copy
│   ├── src/types.ts                # API type definitions
│   └── dist/                       # Prebuilt JS
├── scripts/dev.sh                  # Launch script (creates config from template if missing)
├── scripts/build_frontend.sh       # Frontend build script
└── tests/                          # Parsing, profile, emotion, LLM, API tests
```

## Build and Test

```bash
# Rebuild frontend after editing frontend/src
bash scripts/build_frontend.sh

# Python compile check
python3 -m py_compile persona_distiller/*.py recenther/*.py

# Full test suite
python3 -m pytest -q
```

Tests cover multi-format parsing and encoding, typo filtering, sample thresholds, confidence factor changes, independent dual-persona distillation, psychological consistency for avoidant personas, global Jungian calibration, emotion mode with real silence and recovery, daily / weekly / monthly memory hierarchy and first impressions, time-range Q&A, profile / psychology / emotion / memory editing, AI merge fallback, export, and full HTTP API flows. API and AI tests start temporary services on `127.0.0.1` and require local loopback binding.

## Limitations and Privacy

- Parsing, local profiling, and memory computation run locally. The default `auto` setting prefers a configured remote AI channel; profiling is fully offline only when you choose or fall back to local rules. When a remote AI channel is called, sampled chat context and prompts are sent to that provider.
- API keys are read only from server-side environment variables or local config and are never sent to the browser. The repository contains no real keys by default.
- Local rules cannot generate free-form chat. Select a configured AI channel in the chat panel for natural conversation.
- Very long chats are sampled into the `max_context_chars` budget by time span and information density; local statistics still use all valid messages.
- Encrypted database backups must be exported to text, CSV, JSON, HTML, or another supported format first.
- RecentHer is intended for personal chat simulation and character creation. Do not use it for impersonation, harassment, or processing others' sensitive data without consent.

## License

RecentHer is released under the **Apache License 2.0**, Copyright 2026 George Wang. See [LICENSE](LICENSE) for the complete terms and [NOTICE](NOTICE) for attribution.

The summary below is provided for convenience only; the `LICENSE` text controls:

- **Permitted**: personal use, commercial use, modification, redistribution, private deployment, and derivative works.
- **Required**: retain copyright, license, and `NOTICE` attribution; clearly mark modified files; include the Apache 2.0 license when redistributing.
- **Not granted**: rights to use trademarks, service marks, or product names.
- **Warranty**: provided "AS IS" without express or implied warranties; authors and contributors are not liable for direct or indirect damages.
- **Patents**: contributors grant a patent license that terminates if you initiate patent litigation over the work.

Before uploading to GitHub, verify that `config/api.yaml`, `.env`, and real API keys are never committed.
