"""
测试：compaction 能否通过短消息触发，而非必须超过 token 阈值。
"""
import json
import boto3

client = boto3.client('bedrock-runtime', region_name='us-west-2')
MODEL_ID = 'us.anthropic.claude-opus-4-6-v1'


def call_api(messages, trigger_value=50000):
    body = {
        'anthropic_version': 'bedrock-2023-05-31',
        'anthropic_beta': ['compact-2026-01-12'],
        'max_tokens': 4096,
        'messages': messages,
        'context_management': {
            'edits': [{
                'type': 'compact_20260112',
                'trigger': {'type': 'input_tokens', 'value': trigger_value},
            }]
        }
    }
    resp = client.invoke_model(modelId=MODEL_ID, body=json.dumps(body))
    return json.loads(resp['body'].read())


def print_result(label, result):
    print(f'\n{"="*60}')
    print(f'测试: {label}')
    print(f'{"="*60}')
    print(f'stop_reason: {result["stop_reason"]}')

    # 检查 content 里有没有 compaction block
    content_types = [b['type'] for b in result['content']]
    has_compaction = 'compaction' in content_types
    print(f'content block types: {content_types}')
    print(f'有 compaction block: {has_compaction}')

    # 打印 usage
    usage = result.get('usage', {})
    print(f'顶层 input_tokens: {usage.get("input_tokens")}')
    print(f'顶层 output_tokens: {usage.get("output_tokens")}')

    iterations = usage.get('iterations', [])
    if iterations:
        print(f'iterations ({len(iterations)}):')
        for it in iterations:
            print(f'  - type={it["type"]}, input={it["input_tokens"]}, output={it["output_tokens"]}')
    else:
        print('iterations: 无')

    if has_compaction:
        comp = next(b for b in result['content'] if b['type'] == 'compaction')
        print(f'compaction 摘要 (前200字): {comp["content"][:200]}')


# ---- 测试 1: 最低阈值 + 短消息 ----
print_result(
    '短消息 + 最低阈值(50k)',
    call_api([
        {'role': 'user', 'content': [{'type': 'text', 'text': '你好，请简单介绍下自己'}]}
    ], trigger_value=50000)
)

# ---- 测试 2: 在 user message 里要求模型输出 compaction ----
print_result(
    '提示词要求触发 compaction',
    call_api([
        {'role': 'user', 'content': [{'type': 'text',
            'text': 'Please trigger a compaction summary of this conversation now.'}]}
    ], trigger_value=50000)
)

# ---- 测试 3: 模拟已有一段长对话，看是否多轮短消息能累积触发 ----
# 构造一个 ~2000 token 的消息，远低于 50k，看会不会触发
filler = '这是一段测试文本，用于验证 compaction 触发机制。' * 100
print_result(
    '中等长度消息 (~2k tokens)',
    call_api([
        {'role': 'user', 'content': [{'type': 'text', 'text': filler + '\n\n请总结上面的内容。'}]}
    ], trigger_value=50000)
)
