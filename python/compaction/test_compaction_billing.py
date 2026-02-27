"""
测试：构造超过 50k tokens 的输入，触发 compaction，验证 usage.iterations 计费结构。
"""
import json
import boto3

client = boto3.client('bedrock-runtime', region_name='us-west-2')
MODEL_ID = 'us.anthropic.claude-opus-4-6-v1'
TRIGGER = 50000  # 最低阈值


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


# 构造 ~55k tokens 的输入（英文约 4 字符/token，所以 ~220k 字符）
# 用不同的段落避免模型把它当成纯重复
filler_parts = []
for i in range(900):
    filler_parts.append(
        f'Section {i}: The quick brown fox jumps over the lazy dog. '
        f'This is paragraph number {i} in our test document about software engineering. '
        f'We are testing context compaction on Amazon Bedrock with Claude Opus 4.6. '
        f'Each section contains unique identifiers to make the content non-trivial. '
    )
filler = '\n'.join(filler_parts)

messages = [
    {'role': 'user', 'content': [{'type': 'text', 'text': filler + '\n\nPlease reply with one sentence summarizing what this text is about.'}]}
]

# 先用 count_tokens 确认输入超过阈值
count_body = {
    'anthropic_version': 'bedrock-2023-05-31',
    'anthropic_beta': ['compact-2026-01-12'],
    'max_tokens': 1024,
    'messages': messages,
    'context_management': {
        'edits': [{'type': 'compact_20260112', 'trigger': {'type': 'input_tokens', 'value': TRIGGER}}]
    }
}

print(f'填充文本长度: {len(filler):,} 字符')
print(f'Compaction 触发阈值: {TRIGGER:,} tokens')
print()

# 发起请求
print('正在调用 API...')
result = call_api(messages)

# 分析结果
print(f'\nstop_reason: {result["stop_reason"]}')

content_types = [b['type'] for b in result['content']]
has_compaction = 'compaction' in content_types
print(f'content block types: {content_types}')
print(f'有 compaction block: {has_compaction}')

if has_compaction:
    comp = next(b for b in result['content'] if b['type'] == 'compaction')
    print(f'\n--- compaction 摘要 (前300字) ---')
    print(comp['content'][:300])
    print('---')

# 打印 usage 详情
usage = result.get('usage', {})
print(f'\n=== 计费详情 ===')
print(f'顶层 input_tokens:  {usage.get("input_tokens"):,}')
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
    print(f'顶层 vs 合计差异: input 差 {total_in - usage["input_tokens"]:,},  output 差 {total_out - usage["output_tokens"]:,}')

    # 找 compaction 迭代的消耗
    comp_iters = [it for it in iterations if it['type'] == 'compaction']
    msg_iters = [it for it in iterations if it['type'] == 'message']
    if comp_iters:
        ci = comp_iters[0]
        print(f'\ncompaction 迭代消耗: input={ci["input_tokens"]:,}  output={ci["output_tokens"]:,}')
    if msg_iters:
        mi_in = sum(m['input_tokens'] for m in msg_iters)
        mi_out = sum(m['output_tokens'] for m in msg_iters)
        print(f'message 迭代合计:    input={mi_in:,}  output={mi_out:,}')
        print(f'顶层 == message 合计? input: {usage["input_tokens"] == mi_in},  output: {usage["output_tokens"] == mi_out}')
else:
    print('\n未产生 iterations（compaction 未触发）')
