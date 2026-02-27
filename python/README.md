# Bedrock 功能测试脚本

针对 Amazon Bedrock 功能的验证测试和示例代码。

## 目录结构

```
./
├── api-key/              # API Key 认证方式
├── compaction/           # Compaction（上下文压缩）
├── computer-use/         # Computer Use（计算机使用）
├── interleaved-thinking/ # Interleaved Thinking（交错思考）
├── ipc/                  # IPC（输入 Prompt 缓存示例）
├── nova/                 # Amazon Nova 模型示例
├── prompt_cache/         # Prompt Cache（提示词缓存）
├── structured_output/    # Structured Output（结构化输出）
├── token-counting/       # Token Counting（Token 计数）
├── vpc-endpoint/         # VPC Endpoint 访问
└── README.md
```

---

## api-key/ — API Key 认证

通过 Bearer Token 方式访问 Bedrock，无需 SigV4 签名。

| 文件 | 说明 |
|------|------|
| `basic.py` | 两种方式：boto3 SDK（环境变量注入）+ 原生 HTTP 请求（Authorization Header） |

---

## compaction/ — 上下文压缩

服务端自动压缩长上下文，降低后续请求 token 用量。需启用 `anthropic_beta: ['compact-2026-01-12']`。

| 文件 | 说明 |
|------|------|
| `test_compaction_trigger.py` | 验证触发条件：只有 input tokens 超阈值才触发，提示词无法触发 |
| `test_compaction_billing.py` | 验证 `usage.iterations` 计费结构：顶层 usage 仅含 message 迭代 |
| `test_compaction_tooluse.py` | 验证 tool use + compaction 交互：tool_use 算在 message 迭代 |
| `test_compaction_double.py` | 验证多轮连续压缩：每次请求最多 1 次压缩

### 关键结论

1. **触发条件** — 纯服务端机制，`trigger_tokens` 最低 50,000，无法通过提示词触发
2. **iterations 数组始终存在** — 未压缩时 1 条 `[message]`，压缩时 2 条 `[compaction, message]`
3. **顶层 usage 会严重低估成本** — 只反映 message 迭代，不含 compaction 消耗；真实费用须遍历 iterations 求和
4. **tool_use 属于 message 迭代** — 包含在顶层 usage 中
5. **多轮压缩实测数据**：
   ```
   ┌────────┬──────────────────┬───────────────────┬───────────────┬────────────────┬─────────────┐
   │        │ compaction input │ compaction output  │ message input │ message output │ 顶层 input  │
   ├────────┼──────────────────┼───────────────────┼───────────────┼────────────────┼─────────────┤
   │ 第1轮  │          60,582 │               200 │           229 │             83 │         229 │
   │ 第2轮  │          60,822 │               333 │           343 │             72 │         343 │
   │ 第3轮  │          60,925 │               443 │           455 │             95 │         455 │
   └────────┴──────────────────┴───────────────────┴───────────────┴────────────────┴─────────────┘
   三轮顶层合计 1,027 input tokens，实际总消耗 183,329，差 178 倍
   ```

---

## computer-use/ — 计算机使用

Claude Computer Use 功能，通过 `computer_20250124` 工具让模型操控屏幕。需启用 `anthropic_beta: ['computer-use-2025-01-24']`。

| 文件 | 说明 |
|------|------|
| `converse.py` | Converse API — 通过 `additionalModelRequestFields` 传入 Computer Use 工具 |
| `invoke_model.py` | InvokeModel API — 原生请求体直接定义 Computer Use 工具 |

---

## interleaved-thinking/ — 交错思考

在 Tool Use 多轮交互中启用 Interleaved Thinking，让模型在每次工具调用之间进行思考推理。需启用 `anthropic_beta: ['interleaved-thinking-2025-05-14']`。

| 文件 | 说明 |
|------|------|
| `invoke.py` | InvokeModel API — 单轮请求启用交错思考 + Tool Use，同时演示 HTTP 请求方式 |
| `multi-turn.py` | 多轮 Tool Use + 交错思考完整流程（Anthropic SDK），保留 thinking blocks 传回 |
| `multi-turn-omit-thinking.py` | 与 `multi-turn.py` 相同流程，对比省略 thinking blocks 的处理方式 |

---

## ipc/ — 输入 Prompt 缓存示例

不同 API 下使用 `cachePoint` / `cache_control` 的示例。

| 文件 | 说明 |
|------|------|
| `converse_stream_claude.py` | Converse Stream API — 使用 `cachePoint` 在 messages 和 toolConfig 中设置缓存断点 |
| `invoke_model_claude.py` | InvokeModel API — 使用 `cache_control` 在 messages 和 tools 中设置缓存 |

---

## nova/ — Amazon Nova 模型示例

Amazon Nova 系列模型（Nova Lite / Pro / Premier）的各种调用示例。

| 文件 | 说明 |
|------|------|
| `converse_baisc.py` | Converse API 基础调用 |
| `converse_image.py` | Converse API 图片输入（多模态） |
| `converse_stream_priority.py` | Converse Stream + `serviceTier: priority` 优先级调用 |
| `converse_with_cache_and_stop.py` | Converse API + cachePoint + stopSequences 组合使用 |
| `invoke_basic.py` | InvokeModel Stream 基础调用，含 TTFT 计时 |
| `web_grounding_converse.py` | Web Grounding — Converse API + `nova_grounding` systemTool |
| `web_grounding_converse_stream.py` | Web Grounding — Converse Stream 版本 |
| `web_grounding_invoke.py` | Web Grounding — InvokeModel API |
| `web_grounding_invoke_stream.py` | Web Grounding — InvokeModel Stream 版本 |

---

## structured_output/ — 结构化输出

强制模型按 JSON Schema 或 Strict Tool Use 输出结构化数据。

| 文件 | 说明 |
|------|------|
| `structured_output_invokemodel.py` | InvokeModel API — JSON Schema 输出（Claude + 开源模型） |
| `structured_output_converse_json_schema.py` | Converse API — JSON Schema 输出（Claude + 开源模型） |
| `structured_output_strict_tool_use.py` | Strict Tool Use — Converse & InvokeModel 双 API 示例 |
| `structured_output_strict_tool_use_opensource.py` | Strict Tool Use — 开源模型兼容性测试 |
| `structured_output_combined.py` | JSON Schema + Strict Tool Use 组合使用（Agent 工作流） |
| `test_converse_strict_v2.py` | Converse API strict tool use 验证（无 additionalProperties） |
| `test_ref_support.py` | `$ref/$defs` 和递归 Schema 支持测试 |

---

## prompt_cache/ — 提示词缓存

1 小时 TTL 缓存，减少重复 System Prompt 的 token 计费。

| 文件 | 说明 |
|------|------|
| `test_prompt_cache_billing.py` | 验证 cache write/read 计费字段 + 连续请求缓存命中 |

### 关键结论

1. **首次请求写入** — `cache_creation_input_tokens` > 0，细分到 `ephemeral_1h_input_tokens`
2. **后续请求命中** — `cache_read_input_tokens` 精确等于首次写入量，`cache_creation` 归零
3. **非缓存 input 极小** — 仅含 user message（~30 tokens），SP 部分完全走缓存
4. **1h TTL 细分** — `usage.cache_creation` 子对象区分 5m 和 1h 写入量

### 与 Compaction 的关系

Compaction 只修改 messages，不动 System Prompt / Tools，但缓存基于前缀匹配。需在 SP 末尾单独设 `cache_control` 断点，否则 compaction 后 SP 缓存也会失效。详见 PPT 图 5。

---

## token-counting/ — Token 计数

使用 Bedrock `count_tokens` API 在不实际调用模型的情况下预估 token 用量。

| 文件 | 说明 |
|------|------|
| `converse.py` | Converse 格式输入的 token 计数（含 toolConfig） |
| `invoke.py` | InvokeModel 格式输入的 token 计数 |

---

## vpc-endpoint/ — VPC Endpoint 访问

通过 VPC Endpoint 私网访问 Bedrock Runtime，无需走公网。

| 文件 | 说明 |
|------|------|
| `converse_baisc.py` | 指定 `endpoint_url` 通过 VPC Endpoint 调用 Converse API |

---

## 运行方式

```bash
# 单个测试
python ./compaction/test_compaction_trigger.py

# 结构化输出示例
python ./structured_output/structured_output_invokemodel.py

# Nova Web Grounding
python ./nova/web_grounding_converse.py
```

> 所有 live 测试会产生实际 API 调用和费用，compaction 测试单次约消耗 60k+ input tokens。
