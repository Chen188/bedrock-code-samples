"""
测试：compaction block 之后再塞大量内容，看能否触发二次压缩，
以及 iterations 数组会有几条记录。
"""
import json
import boto3

client = boto3.client('bedrock-runtime', region_name='us-west-2')
MODEL_ID = 'us.anthropic.claude-opus-4-6-v1'
TRIGGER = 50000


def call_api(messages):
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
    resp = client.invoke_model(modelId=MODEL_ID, body=json.dumps(body))
    return json.loads(resp['body'].read())


def print_result(label, result):
    print(f'\n{"="*60}')
    print(f'{label}')
    print(f'{"="*60}')
    print(f'stop_reason: {result["stop_reason"]}')
    content_types = [b['type'] for b in result['content']]
    print(f'content types: {content_types}')

    usage = result.get('usage', {})
    print(f'顶层 input: {usage.get("input_tokens"):,}  output: {usage.get("output_tokens"):,}')

    iterations = usage.get('iterations', [])
    total_in, total_out = 0, 0
    print(f'iterations ({len(iterations)} 个):')
    for it in iterations:
        print(f'  [{it["type"]}] input={it["input_tokens"]:,}  output={it["output_tokens"]:,}')
        total_in += it['input_tokens']
        total_out += it['output_tokens']
    print(f'iterations 合计: input={total_in:,}  output={total_out:,}')

    # 数一下有几个 compaction block
    comp_blocks = [b for b in result['content'] if b['type'] == 'compaction']
    print(f'content 中 compaction block 数量: {len(comp_blocks)}')
    for i, cb in enumerate(comp_blocks):
        print(f'  compaction[{i}] 前100字: {cb["content"][:100]}')

    return result


def make_filler(tag, n=1200):
    parts = []
    for i in range(n):
        parts.append(
            f'[{tag} Section {i}] The quick brown fox jumps over the lazy dog. '
            f'Paragraph {i} about software engineering and context compaction testing. '
            f'Each section has unique identifiers to avoid trivial deduplication. '
        )
    return '\n'.join(parts)


# ---- 第 1 步：触发第一次 compaction ----
filler1 = make_filler('ROUND1')
messages = [
    {'role': 'user', 'content': [{'type': 'text', 'text': filler1 + '\n\nSummarize in one sentence.'}]}
]
print('第 1 步：触发首次 compaction...')
r1 = print_result('第 1 次请求（首次压缩）', call_api(messages))

# ---- 第 2 步：拿到 compaction block，后面追加大量新内容 ----
messages.append({'role': 'assistant', 'content': r1['content']})

# 追加一大段新内容，超过 50k tokens
filler2 = make_filler('ROUND2')
messages.append({
    'role': 'user',
    'content': [{'type': 'text', 'text': filler2 + '\n\nSummarize this new content in one sentence.'}]
})

print('\n第 2 步：compaction block 之后追加 ~60k tokens 新内容...')
r2 = print_result('第 2 次请求（二次压缩？）', call_api(messages))

# ---- 第 3 步：如果二次压缩成功，再来一轮 ----
messages.append({'role': 'assistant', 'content': r2['content']})
filler3 = make_filler('ROUND3')
messages.append({
    'role': 'user',
    'content': [{'type': 'text', 'text': filler3 + '\n\nSummarize this third batch in one sentence.'}]
})

print('\n第 3 步：再追加 ~60k tokens...')
r3 = print_result('第 3 次请求（三次压缩？）', call_api(messages))
