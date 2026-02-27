"""
测试两个问题：
1. tool use + compaction 时，tool use 的消耗算在顶层还是 iterations？
2. iterations 数组是不是只在触发压缩时才出现？可以有几个 obj？
"""
import json
import boto3

client = boto3.client('bedrock-runtime', region_name='us-west-2')
MODEL_ID = 'us.anthropic.claude-opus-4-6-v1'
TRIGGER = 50000


def call_api(messages, tools=None):
    body = {
        'anthropic_version': 'bedrock-2023-05-31',
        'anthropic_beta': ['compact-2026-01-12'],
        'max_tokens': 1024,
        'messages': messages,
        'context_management': {
            'edits': [{
                'type': 'compact_20260112',
                'trigger': {'type': 'input_tokens', 'value': TRIGGER},
            }]
        }
    }
    if tools:
        body['tools'] = tools
    resp = client.invoke_model(modelId=MODEL_ID, body=json.dumps(body))
    return json.loads(resp['body'].read())


def print_result(label, result):
    print(f'\n{"="*60}')
    print(f'测试: {label}')
    print(f'{"="*60}')
    print(f'stop_reason: {result["stop_reason"]}')
    content_types = [b['type'] for b in result['content']]
    print(f'content types: {content_types}')

    usage = result.get('usage', {})
    print(f'\n顶层 input_tokens:  {usage.get("input_tokens"):,}')
    print(f'顶层 output_tokens: {usage.get("output_tokens"):,}')

    iterations = usage.get('iterations', [])
    if iterations:
        total_in, total_out = 0, 0
        print(f'\niterations ({len(iterations)} 个):')
        for it in iterations:
            print(f'  [{it["type"]}] input={it["input_tokens"]:,}  output={it["output_tokens"]:,}')
            total_in += it['input_tokens']
            total_out += it['output_tokens']
        print(f'\niterations 合计: input={total_in:,}  output={total_out:,}')

        msg_iters = [it for it in iterations if it['type'] != 'compaction']
        mi_in = sum(m['input_tokens'] for m in msg_iters)
        mi_out = sum(m['output_tokens'] for m in msg_iters)
        print(f'非compaction迭代合计: input={mi_in:,}  output={mi_out:,}')
        print(f'顶层 == 非compaction合计? input: {usage["input_tokens"] == mi_in},  output: {usage["output_tokens"] == mi_out}')
    else:
        print('\niterations: 空/不存在')
        print(f'"iterations" key 存在: {"iterations" in usage}')


# 构造填充文本 (~60k tokens)
filler_parts = []
for i in range(900):
    filler_parts.append(
        f'Section {i}: The quick brown fox jumps over the lazy dog. '
        f'This is paragraph number {i} in our test document about software engineering. '
        f'We are testing context compaction on Amazon Bedrock with Claude Opus 4.6. '
        f'Each section contains unique identifiers to make the content non-trivial. '
    )
filler = '\n'.join(filler_parts)

tools = [{
    'name': 'get_weather',
    'description': 'Get the current weather for a city',
    'input_schema': {
        'type': 'object',
        'properties': {'city': {'type': 'string'}},
        'required': ['city']
    }
}]


# ---- 测试 1: 无 compaction 时 iterations 结构 ----
print_result(
    '无 compaction（短消息，无 tool use）',
    call_api([
        {'role': 'user', 'content': [{'type': 'text', 'text': 'Say hello.'}]}
    ])
)


# ---- 测试 2: 无 compaction + tool use（短消息 + 工具）----
print_result(
    '无 compaction + tool use（短消息）',
    call_api([
        {'role': 'user', 'content': [{'type': 'text', 'text': "What's the weather in Beijing?"}]}
    ], tools=tools)
)


# ---- 测试 3: compaction + tool use（大输入 + 工具）----
print_result(
    'compaction + tool use（大输入 + 工具）',
    call_api([
        {'role': 'user', 'content': [{'type': 'text',
            'text': filler + "\n\nBased on the above document, what's the weather in Beijing? Use the tool to check."}]}
    ], tools=tools)
)


# ---- 测试 4: compaction + 多轮对话（大输入来自历史消息累积）----
# 模拟：前面有个大 assistant 回复，然后 user 追问
print_result(
    'compaction（大输入来自 assistant 历史消息）',
    call_api([
        {'role': 'user', 'content': [{'type': 'text', 'text': 'Write a very long document.'}]},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': filler}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': 'Summarize the above in one sentence.'}]},
    ])
)
