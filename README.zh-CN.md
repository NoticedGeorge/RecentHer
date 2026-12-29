# RecentHer

[English](README.md) | [中文](README.zh-CN.md)

RecentHer 是一个从双人或多方聊天记录中蒸馏人物，并让你在蒸馏完成后直接和角色聊天的本地程序。它不只提取姓名、职业和几句口头禅，还会学习人物轮廓、心理边界、情绪模式、说话方式、表情包习惯，以及带时间轴和遗忘衰减的共同记忆。

界面采用黑色主色调、蓝色强调与白色文字的极简黑白蓝配色，只保留核心工作区。中文 / English 可一键切换，页脚标注作者 George Wang。

## 核心能力

- **选择蒸馏对象**：解析后列出全部参与者，可只蒸馏其中一位、双方都蒸馏或全选；每位对象拥有独立画像、心理模型、记忆与聊天会话。
- **17 项人物轮廓**：姓名/称呼、性别、年龄、身份、职业、所在地、教育背景、家庭情况、情感状态、性取向、性格、兴趣爱好、生活习惯、作息规律、价值观、社交方式，以及情绪模式与触发点。每个轮廓点都有详细说明、原文依据、置信度，并支持用户修改。
- **详细心理画像**：参考依恋理论、心理防御机制和荣格八维（Ni/Ne/Si/Se/Ti/Te/Fi/Fe），生成依恋模式、认知风格、情绪调节、防御机制、亲密边界、冲突应对、压力反应、信任节奏、核心需要与恐惧等维度，并附带扮演硬规则，避免回避型角色突然深情表白等心理失真。
- **荣格八维整体校准**：八维分数从整体分布统一校准，区分功能偏好、功能栈和类型倾向，并给出可编辑的综合评价，作为角色扮演的参考依据。
- **五维连续情绪模式**：以开心、难过、愤怒、兴奋、平稳五个连续维度记录情绪值，学习触发原因、相似联想、表达方式、冷处理/不回消息倾向和恢复条件。普通互动按小步变化，重大事件才允许明显跳变；多个情绪分值接近时归为平稳。角色会真实地短句、冷处理或暂时不回消息，回复长度也随情绪和话题变化，不被平均句长限制。
- **样本量与置信度**：默认建议至少 1000 条有效消息。样本不足会在解析、分析、画像和界面中提示，并自动下调置信度；置信度拆解为样本量、噪声率、证据支持度和原始分数等因子。
- **手误与乱码过滤**：解析阶段识别键盘连按、重复按键、单键误触、符号误触、无意义字母串与编码乱码，高置信度噪声会被忽略并计数；聊天阶段输入疑似手误时也会直接忽略，不写入会话历史。
- **时间轴与情绪记忆**：共同经历、约定、偏好、人物事实与内部梗都带时间戳、相对时间、情绪标签和情绪强度；统计情绪强烈记忆点、最近聊天记录点与平均保留度。
- **真人式遗忘衰减**：根据距今时间、情绪强度和重要度计算保留度；越久远的记忆越模糊，角色只记得大意，不会强行背诵久远细节。
- **日 / 周 / 月记忆层级**：每日计算情绪等级、值得记住程度、周重要性和月重要性；汇总每周、每月最重要的事件，并为最近三周每天保留一句“第一印象”。用户询问“上周 / 上个月 / 最近三周 / 某天发生什么”时，聊天会直接给出对应日期和最重要事件。
- **逐日增量蒸馏与时间隔离 React**：按天判断情绪等级、内容是否值得记忆、是否出现有效人物轮廓或情绪触发线索，并为每一天生成只依赖截至当日记忆的 React；未来消息不会进入过去某天的 React，最后再整体复扫更新长期画像与记忆。
- **时间感知**：蒸馏、每日 React 和聊天提示词都会注入今天日期、星期与最近一次聊天时间，让角色具备正常时间感。
- **说话方式与表情包学习**：提取语气标签、句长和句式、标点习惯、笑声写法、口头禅、高频短语、代表性原话、Emoji 偏好、方括号表情、颜文字、动画表情和贴纸触发情境。
- **蒸馏后直接聊天**：蒸馏完成默认进入聊天工作区，可随时切换查看“人物特征 / 心理画像 / 记忆与共同经历 / 每日蒸馏”；聊天会自动注入人设、心理边界、说话方式、情绪状态与相关记忆。
- **信息编辑与即时同步**：人物速写、17 项轮廓、心理维度、荣格八维、八维综合评价、心理一致性规则、共同记忆均可编辑；保存后立即同步提示词与已有聊天会话。
- **多 AI 渠道与默认优先 AI**：可在 YAML 中配置 OpenAI 兼容接口、Anthropic、Gemini 或本地 Ollama。`default_channel: auto` 会优先选择已配置的非本地 AI 渠道；没有可用 AI 时回退本地规则生成画像。AI 调用失败会自动回退本地规则并在界面提示原因。

## 快速开始

环境要求：Python 3.10+、`PyYAML`。前端 `dist` 已预编译，日常运行不需要 Node.js；只有修改前端源码后才需要重新构建。

```bash
cd /path/to/RecentHer

# 首次运行：从无密钥模板生成本地配置（config/api.yaml 已被 Git 忽略）
cp config/api.example.yaml config/api.yaml

# 启动本地 Web 服务（默认端口 8765）
bash scripts/dev.sh

# 或直接运行
python3 -m recenther serve --config config/api.yaml --open
```

打开 `http://127.0.0.1:8765`。`scripts/dev.sh` 在缺少 `config/api.yaml` 时也会自动从示例模板创建。旧的 `python3 -m persona_distiller` 入口与 `persona-distiller` 命令仍保留兼容。

### 配置 DeepSeek 或其他 AI 渠道

仓库不保存任何真实 API Key。推荐通过环境变量注入：

```bash
export DEEPSEEK_API_KEY="你的 DeepSeek 密钥"
export OPENAI_API_KEY="你的 OpenAI 密钥"
export ANTHROPIC_API_KEY="你的 Anthropic 密钥"
export GEMINI_API_KEY="你的 Gemini 密钥"

# 检查渠道是否就绪（不会输出密钥）
python3 -m recenther channels --config config/api.yaml

# 启动服务
python3 -m recenther serve --config config/api.yaml
```

默认渠道是 `auto`：只要配置了可用的 AI 密钥，就会优先使用 AI 渠道（例如 DeepSeek）；只有没有任何可用 AI 时才会回退 `local` 本地规则。本地规则适合离线画像，本地规则渠道本身不能生成自然聊天回复。

## 使用流程

1. **导入聊天记录**：拖入文件、选择文件或直接粘贴文本；也支持占位符、图片与表情记录。
2. **检查解析结果**：查看识别格式、编码、参与者、消息数、样本量阈值、手误/乱码忽略数和示例预览。
3. **选择蒸馏对象**：勾选任意参与者，或使用“仅某人 / 全部蒸馏 / 清空”快捷按钮。
4. **选择 AI 渠道**：默认优先使用已配置的 AI 渠道；你可以随时切换到其他模型或本地规则进行离线画像。
5. **开始蒸馏**：程序会依次完成每日增量蒸馏、情绪与记忆学习、时间隔离 React、整体复扫和最终画像生成。
6. **直接聊天**：完成后自动进入聊天工作区。发送消息时会携带人物轮廓、心理边界、说话方式、时间感知、相关记忆与当前情绪状态。
7. **控制情绪模式**：聊天页可开启或关闭“情绪模式”。开启后角色会在开心、难过、愤怒、兴奋、平稳之间连续变化，情绪强烈时可能暂时不回消息；关闭后保持平稳并正常回复。
8. **查看并修改资料**：切换“人物特征 / 心理画像 / 记忆与共同经历 / 每日蒸馏”，点击编辑即可修改轮廓、心理维度、八维评价、规则和记忆。
9. **导出结果**：支持导出 Markdown、YAML 或 JSON，导出文件名以 `recenther-` 开头。

## 样本量、手误过滤与置信度

### 样本量检测

`config/api.yaml` 中默认配置：

```yaml
app:
  min_sample_messages: 1000
```

- 有效消息数低于阈值时，解析结果返回 `sample_low: true`，分析结果与画像页显示低样本警告。
- 画像置信度不会被静默忽略：`confidence_factors` 会记录 `sample_size`、`chat_sample_size`、`sample_threshold`、`sample_factor`、`quality_factor`、`noise_ratio`、`supported_attributes`、`raw_score` 与 `adjusted_score`。
- 样本量越小，`sample_factor` 越低，最终置信度会相应下调。噪声比例越高，`quality_factor` 也会降低。

### 手误与乱码过滤

解析器会忽略高置信度的键盘连按、重复按键、单键误触、符号误触、无意义字母串和编码乱码，并保护 `ok`、`哈哈`、`[动画表情]` 等有效短消息。被忽略的消息不计入有效样本，也不会进入人物分析。

解析响应会提供：

- `ignored_noise_count`：忽略数量。
- `ignored_noise_examples`：最多 5 条示例，包含发送者、内容和原因。

聊天时如果用户输入疑似手误，接口返回 `ignored_input: true` 与 `did_reply: false`，前端只提示原因，不把该输入加入聊天历史，也不会触发 LLM 调用。

## 情绪模式

情绪模式不是固定回复模板，而是人物心理模型的一部分：

- **五维连续情绪**：开心、难过、愤怒、兴奋、平稳，每个维度都有 0–1 分值和可解释触发原因；分值接近或整体波动很小时自动归为平稳。
- **量化且连续**：普通刺激通常带来约 0.05–0.30 的增量，常规单轮上限约 0.24，连续升级上限约 0.34；只有分手、背叛、重大好消息等特别事件才允许最高约 0.55 的跳变。没有新刺激时会逐步回落，时间越久衰减越明显。
- **上升与下降来源**：被忽视、被催促、被否定、边界被侵犯、信任受损等会推高愤怒或难过；好消息、共同期待会推高兴奋；被在意、被安抚或玩笑互动会推高开心；道歉、解释、稳定安抚会降低负面情绪。
- **回复长度随情绪变化**：不再机械套用平均句长。简单回应可以很短，兴奋、开心、信任对方、解释重要问题或情绪强烈时可以自然写成长消息。
- **每日学习**：逐日蒸馏会输出 `emotion_triggers_learned` 和 `emotion_events`，学习当天出现的情绪触发点，并合并进长期情绪画像。
- **相似原因联想**：除字面触发词外，还会从相似原因、边界被侵犯、被忽视、被催促、信任受损等情境进行联想，避免只机械匹配关键词。
- **真实反应**：开启 `emotion_mode` 后，角色可能语气变冷、回复简短、延迟或暂时不回消息。服务端返回 `did_reply: false`，并在历史中写入 `silent: true` 的占位项，前端显示“暂时没有回复”。
- **持续与恢复**：情绪会跨轮持续，不会因对方追问就立刻恢复。对方道歉、解释、安抚或给出空间后，情绪会逐步缓和。
- **参与其他维度**：情绪画像会影响人格轮廓、心理一致性规则、记忆价值判断、每日 React 与聊天提示词。
- **可关闭**：请求传 `emotion_mode: false` 即关闭情绪模拟，角色会回到平稳状态并正常调用模型回复。

## 记忆与时间系统

- **完整时间轴**：每条记忆包含 `timestamp`、`date`、`age_days`、`relative_time`、`emotion`、`emotion_score`、`importance`、`retention`、`memory_clarity`、`is_recent`、`is_emotional_peak`。
- **情绪峰值与最近记录**：单独统计情绪强烈的记忆点，以及最近聊天记录点和对应时间。
- **日 / 周 / 月层级**：每天计算情绪等级、值得记住程度、周重要性与月重要性；周/月摘要保留最重要事件。
- **近三周第一印象**：最近 21 天每天保留一句第一印象，方便角色在被问到近期事件时快速回忆。
- **时间隔离每日 React**：每天的 React 只使用截至当日为止的记忆；未来消息不会泄漏到过去。
- **整体复扫**：完成逐日蒸馏后再次扫描全部记录，更新最终画像、记忆层级和长期模式。
- **遗忘衰减**：越久远的记忆越模糊；提示词中使用低清晰度描述，保留“记得大概”而非逐字复述。

## 支持的聊天记录格式

| 类型 | 典型格式 | 支持情况 |
| --- | --- | --- |
| 微信 / QQ 文本 | `2025-01-01 12:00:00 张三` 换行消息体；`张三(12345)` 昵称后缀 | 支持块状多行消息、内联消息、时间戳归一化 |
| 通用文本 | `张三：你好`、`张三: 你好`、`[2025-01-01 12:00:00] 张三: 你好` | 支持无时间戳双人对话 |
| WhatsApp | `[12/31/23, 10:30:22 PM] Alice: hi` | 支持 AM/PM 日期时间转换 |
| CSV / TSV | `time,sender,content`、`时间,发送者,内容` | 自动探测分隔符与表头，兼容 GBK/GB18030 |
| JSON | Telegram、Discord、`messages/chat/data/records` 通用数组 | 支持字符串或分段文本、photo、sticker |
| JSONL / NDJSON | 每行一条消息对象 | 支持发送者/内容字段同义键 |
| HTML | 聊天记录表格导出 | 去除脚本、样式、标签并转换表格行 |
| XML | `<message>` / `<msg>` / `<record>` 节点 | 支持短信备份等属性式记录 |
| QQ CQ 码 | `[CQ:image,...]`、`[CQ:face,...]`、`[CQ:mface,...]` | 转为 `[图片]` / `[表情]` / `[动画表情]` 参与统计 |

常见媒体占位符会被分类：`[图片]`/`[照片]`、`[动画表情]`/`[贴纸]`、`[表情]`、`[语音]`、`[视频]`、`[文件]`，以及 `[捂脸]`、`[旺柴]` 等方括号表情。

最小通用格式：

```text
2025-01-01 12:00:00 张三
你好
```

```text
张三：你好
李四：你好呀
```

或 JSON：

```json
{
  "messages": [
    {"sender": "张三", "time": "2025-01-01 12:00:00", "content": "你好"},
    {"sender": "李四", "time": "2025-01-01 12:01:00", "content": "你好呀"}
  ]
}
```

## AI 渠道配置

仓库只提交无密钥模板 `config/api.example.yaml`；本地配置文件 `config/api.yaml` 已加入 `.gitignore`，不会上传到 GitHub。首次使用时先执行 `cp config/api.example.yaml config/api.yaml`。密钥通过 `api_key_env` 读取环境变量，不要把真实密钥写入任何将被提交的文件。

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
    label: 本地规则（无需 API）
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

常用字段：

| 字段 | 说明 |
| --- | --- |
| `type` | `heuristic`、`openai_compatible`、`anthropic`、`gemini` |
| `base_url` | API 基础地址；OpenAI 兼容接口自动补全 `/chat/completions` |
| `model` | 模型名 |
| `api_key_env` | 从指定环境变量读取密钥；优先于 `api_key` |
| `api_key` | 可直接配置或使用 `${ENV_NAME}` 展开，不推荐提交真实值 |
| `api_key_required` | 设为 `false` 可连接无需密钥的本地服务 |
| `api_key_header` / `api_key_prefix` | 自定义鉴权头与前缀 |
| `headers` / `extra_body` | 额外请求头与请求 JSON 参数 |
| `temperature` / `max_tokens` / `timeout_seconds` | 覆盖全局参数 |
| `max_context_chars` | 单渠道上下文预算，默认 32000 字符 |
| `chat_temperature` | 角色聊天采样温度，默认 0.85 |
| `chat_history_messages` / `chat_history_chars` | 聊天携带的最近历史预算 |
| `daily_react` | 是否用该渠道生成每日时间隔离 React |
| `daily_react_max_days` | 每日 React 最多 AI 调用天数，默认 31 |

## 命令行用法

```bash
# 启动 Web 服务（默认命令）
python3 -m recenther serve --config config/api.yaml --host 127.0.0.1 --port 8765

# 直接蒸馏文件，仅蒸馏某个人
python3 -m recenther distill data/samples/chat_demo.txt \
  --speaker 陈默 --channel local --format md -o /tmp/chenmo.md

# 同时蒸馏所有参与者
python3 -m recenther distill data/samples/chat_demo.txt \
  --all --channel local --format yaml -o /tmp/personas.yaml

# 查看渠道状态
python3 -m recenther channels --config config/api.yaml

# 查看版本
python3 -m recenther --version
```

不传 `--speaker` 或 `--all` 时，命令会列出可用对象并要求明确选择。旧命令 `python3 -m persona_distiller` 仍可使用。

## HTTP API

服务默认监听 `127.0.0.1:8765`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查，返回 `name: "RecentHer"` 与版本 |
| `GET` | `/api/channels` | 渠道列表、默认渠道与配置状态（不返回密钥） |
| `GET` | `/api/sample` | 内置示例聊天 |
| `POST` | `/api/parse` | 解析文件字节或 JSON `{content}` / `{content_base64, filename}` |
| `POST` | `/api/analyze` | 蒸馏：`{parse_id, speakers, channel}` |
| `POST` | `/api/chat/session` | 创建会话：`{analysis_id, speaker, channel?, emotion_mode?}` |
| `POST` | `/api/chat` | 聊天：支持 `message`、`emotion_mode`；返回回复、情绪、静默和忽略状态 |
| `POST` | `/api/profile/update` | 编辑人物、心理、八维评价与记忆 |
| `POST` | `/api/export` | 导出 `md` / `yaml` / `json` |

### 解析与分析字段

`/api/parse` 返回 `sample_size`、`sample_threshold`、`sample_low`、`ignored_noise_count`、`ignored_noise_examples`、`warnings` 等字段。

`/api/analyze` 的 `meta` 包含 `sample_size`、`sample_threshold`、`sample_low`、`ignored_noise_count`、`warnings`；每个 `profile` 包含 `confidence_factors`、`emotion_profile`、`psychology` 和带层级的时间记忆。`daily_distillation` 中每天包含 `emotion_events`、`emotion_triggers_learned`、`memory_worthiness`、`remember`、`week_importance`、`month_importance`、`first_impression`、`reaction` 与 `memory_cutoff`。

### 聊天字段

请求示例：

```json
{
  "analysis_id": "上一步返回的 analysis_id",
  "speaker": "陈默",
  "channel": "deepseek",
  "message": "还记得我们上周约了什么吗？",
  "emotion_mode": true
}
```

响应关键字段：

| 字段 | 说明 |
| --- | --- |
| `reply` | 角色回复；静默时为空字符串 |
| `did_reply` | 是否实际回复；情绪模式下可能为 `false` |
| `emotion_mode` | 当前会话是否开启情绪模式 |
| `emotion_state` | 当前情绪、强度、原因、相似联想、触发时间、恢复条件与下一轮行为 |
| `emotion_intensity` / `emotion_reason` | 便于前端显示的当前情绪摘要 |
| `next_behavior` | 本轮行为倾向，如忽略手误或暂时不接话 |
| `ignored_input` / `ignored_reason` | 是否因疑似手误被忽略以及原因 |
| `history` | 完整历史；静默回复包含 `silent: true` 的 assistant 占位 |

### 示例命令

```bash
# 解析
curl -s -X POST "http://127.0.0.1:8765/api/parse?filename=demo.txt" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @data/samples/chat_demo.txt

# 蒸馏
curl -s -X POST "http://127.0.0.1:8765/api/analyze" \
  -H "Content-Type: application/json" \
  -d '{"parse_id":"上一步返回的 parse_id","speakers":["陈默","林夏"],"channel":"local"}'

# 聊天（开启情绪模式）
curl -s -X POST "http://127.0.0.1:8765/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"上一步返回的 analysis_id","speaker":"陈默","channel":"deepseek","message":"你怎么又不回我？","emotion_mode":true}'

# 修改轮廓点并同步聊天
curl -s -X POST "http://127.0.0.1:8765/api/profile/update" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"上一步返回的 analysis_id","speaker":"陈默","attribute_key":"hobbies","value":"摄影、徒步","details":["周末喜欢带相机徒步"],"confidence":0.9}'

# 修改心理维度、八维评价和一致性规则
curl -s -X POST "http://127.0.0.1:8765/api/profile/update" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"上一步返回的 analysis_id","speaker":"陈默","psychology_updates":[{"psychology_key":"attachment_style","value":"偏回避型（倾向）","confidence":0.9,"details":["面对感情追问先退开，不要突然深情表白"]}],"jungian_evaluation":{"value":"整体偏向内倾判断与内倾直觉","summary":"证据主要来自独处恢复、抽象表达与对关系压力的回避。"},"roleplay_rules":["面对感情追问保持回避和留白，不能突然深情坦白。"]}'

# 新增共同记忆
curl -s -X POST "http://127.0.0.1:8765/api/profile/update" \
  -H "Content-Type: application/json" \
  -d '{"analysis_id":"上一步返回的 analysis_id","speaker":"陈默","new_memories":[{"title":"一起看海","summary":"周末约好去海边看日落。","timestamp":"2025-03-10 20:00:00","emotion":"开心","emotion_score":0.9,"importance":0.95,"shared":true}]}'
```

## 画像与推断边界

本地规则扫描明确自述与可核验统计，AI 渠道在此基础上做语义归纳，并被要求提供依据。敏感字段遵循保守策略：

- 性别、年龄、性取向：只有本人明确自述或证据非常直接时才填写，否则标记“未明确提及”。
- 性取向不会根据玩笑、表情包、互动对象、昵称或语气猜测。
- 家庭、性格、爱好等允许合理推断，但会降低置信度，并使用“可能 / 倾向”等措辞。
- AI 返回的敏感字段若缺少依据，会回退本地结果或“未明确提及”。
- 情绪模式和荣格八维属于可解释的倾向性参考，不应被当作临床诊断。

## 项目结构

```text
RecentHer/
├── config/
│   ├── api.example.yaml            # 可提交的无密钥配置模板
│   └── api.yaml                    # 本地配置（已忽略，不提交）
├── data/samples/chat_demo.txt      # 内置双人聊天示例
├── LICENSE                         # Apache License 2.0 完整条款
├── NOTICE                          # 版权与归属声明
├── recenther/                      # RecentHer 包入口
├── persona_distiller/
│   ├── parsers.py                  # 多格式解析、编码探测与手误过滤接入
│   ├── noise.py                    # 键盘连按、误触、乱码与无意义字母串检测
│   ├── emotion.py                  # 五维连续情绪、触发联想与实时情绪状态
│   ├── features.py                 # 人物轮廓、心理、荣格八维、记忆层级与提示词
│   ├── daily.py                    # 逐日增量蒸馏、时间隔离 React 与整体复扫
│   ├── analyzer.py                 # AI 提示词、抽样、并行与合并回退
│   ├── chat.py                     # 聊天渠道解析、记忆召回与历史裁剪
│   ├── llm.py                      # OpenAI 兼容 / Anthropic / Gemini 客户端
│   ├── exporter.py                 # Markdown / YAML / JSON 导出
│   ├── server.py                   # HTTP API 与静态资源服务
│   └── cli.py                      # 命令行入口
├── frontend/
│   ├── index.html
│   ├── styles.css                  # 黑蓝白极简样式
│   ├── src/main.ts                 # 前端交互逻辑
│   ├── src/i18n.ts                 # 中英文界面文本
│   ├── src/types.ts                # API 类型定义
│   └── dist/                       # 预编译 JS
├── scripts/dev.sh                  # 启动脚本（缺配置时自动复制示例）
├── scripts/build_frontend.sh       # 前端构建脚本
└── tests/                          # 解析、画像、情绪、LLM、API 测试
```

## 构建与测试

```bash
# 重新构建前端（修改 frontend/src 后执行）
bash scripts/build_frontend.sh

# Python 编译检查
python3 -m py_compile persona_distiller/*.py recenther/*.py

# 完整测试
python3 -m pytest -q
```

测试覆盖多格式解析与编码、手误过滤、样本量阈值、置信度因子变化、双对象独立蒸馏、心理画像与回避型一致性、荣格八维整体校准、情绪模式与真实静默/恢复、日/周/月记忆层级与第一印象、时间范围问答、人物/心理/情绪/记忆编辑、AI 合并回退、导出与 HTTP API 全流程。API 与 AI 测试会在 `127.0.0.1` 启动临时服务，需要本机允许回环端口监听。

## 已知限制与隐私

- 解析、本地画像与记忆计算均在本机完成；默认 `auto` 会优先使用已配置的远程 AI 渠道，只有选择或回退到本地规则时才完全离线。调用远程 AI 时，抽样后的聊天上下文与提示词会发送到对应服务商。
- API 密钥只从服务端环境变量或本地配置读取，不会发送到浏览器；仓库默认不包含真实密钥。
- 本地规则渠道不具备自然语言生成能力；要直接聊天，请在聊天面板选择已配置的 AI 渠道。
- 超长聊天会按时间跨度和信息密度抽样到 `max_context_chars` 预算内，本地统计仍基于全部有效消息。
- 加密数据库备份需要先导出为文本、CSV、JSON、HTML 等格式再导入。
- RecentHer 仅用于个人聊天模拟与角色创作，请勿用于冒充、骚扰或未经同意处理他人敏感数据。

## 开源协议

本项目采用 **Apache License 2.0** 开源，版权归 **George Wang (2026)** 所有。完整条款见 [LICENSE](LICENSE)，版权与归属声明见 [NOTICE](NOTICE)。

以下为便于理解的协议说明，不替代 `LICENSE` 原文：

- **允许**：个人使用、商业使用、修改源码、再分发、私有部署，以及基于本项目发布衍生作品。
- **需要**：保留版权声明、许可证副本和 `NOTICE` 内容；修改过的文件应清晰标明已修改；再分发时附带 Apache 2.0 许可证。
- **不授予**：商标、服务标记或产品名称的使用许可。
- **免责**：软件按“现状”提供，不附带任何明示或默示担保；作者与贡献者不对使用过程中产生的直接或间接损失承担责任。
- **专利**：贡献者授予专利许可；若你针对本项目发起专利诉讼，相关专利许可将终止。

准备上传到 GitHub 时，请确认 `config/api.yaml`、`.env` 和任何真实 API Key 均未被加入版本控制。
