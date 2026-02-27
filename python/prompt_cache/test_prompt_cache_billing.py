"""
测试：Prompt Cache 计费字段验证 + 连续请求缓存命中。
使用 InvokeModel API + 1h TTL 缓存。

测试 1: 首次请求 → cache_creation_input_tokens > 0（写入缓存）
测试 2: 相同请求再发一次 → cache_read_input_tokens > 0（命中缓存）
"""
import json
import time
import boto3

client = boto3.client('bedrock-runtime', region_name='us-west-2')
MODEL_ID = 'us.anthropic.claude-opus-4-6-v1'

# 构造足够长的 system prompt（需 > 2048 tokens 才能被缓存）
# 约 3000 tokens 的法律文档
legal_sections = []
for i in range(150):
    legal_sections.append(
        f'Article {i+1}. The party of the first part hereby agrees to indemnify and hold harmless '
        f'the party of the second part against all claims, damages, losses, and expenses arising '
        f'from any breach of this agreement. Section {i+1}.1: In the event of dispute, the parties '
        f'shall first attempt mediation in accordance with the rules of the arbitration association. '
        f'Section {i+1}.2: Notwithstanding any provision herein, the aggregate liability shall not '
        f'exceed the total amount paid under this contract during the preceding twelve-month period. '
    )
LONG_SP = '\n'.join(legal_sections)


def call_with_cache(user_msg):
    body = {
        'anthropic_version': 'bedrock-2023-05-31',
        'max_tokens': 256,
        'system': [
            {'type': 'text', 'text': '你是一个法律文档分析助手，以下是完整合同文本：'},
            {'type': 'text', 'text': LONG_SP, 'cache_control': {'type': 'ephemeral', 'ttl': '1h'}},
        ],
        'messages': [
            {'role': 'user', 'content': [{'type': 'text', 'text': user_msg}]}
        ],
    }
    resp = client.invoke_model(modelId=MODEL_ID, body=json.dumps(body))
    return json.loads(resp['body'].read())


def print_usage(label, usage):
    print(f'\n=== {label} ===')
    print(f'  input_tokens:                {usage.get("input_tokens", 0):,}')
    print(f'  output_tokens:               {usage.get("output_tokens", 0):,}')
    print(f'  cache_creation_input_tokens:  {usage.get("cache_creation_input_tokens", 0):,}')
    print(f'  cache_read_input_tokens:      {usage.get("cache_read_input_tokens", 0):,}')
    if 'cache_creation' in usage:
        cc = usage['cache_creation']
        print(f'  cache_creation 细分:')
        for k, v in cc.items():
            print(f'    {k}: {v:,}')


# ---------- 测试 1: 首次请求 → 写入缓存 ----------
print(f'System Prompt 长度: {len(LONG_SP):,} 字符')
print(f'模型: {MODEL_ID}')
print()

print('--- 测试 1: 首次请求（期望 cache write）---')
r1 = call_with_cache('这份合同总共有多少条款？用一句话回答。')
u1 = r1['usage']
print_usage('请求 1 (首次)', u1)

cache_write_1 = u1.get('cache_creation_input_tokens', 0)
cache_read_1 = u1.get('cache_read_input_tokens', 0)

print(f'\n验证: cache_creation_input_tokens > 0 ? {cache_write_1 > 0}  (值={cache_write_1:,})')
print(f'验证: cache_read_input_tokens == 0 ?   {cache_read_1 == 0}  (值={cache_read_1:,})')

if cache_write_1 == 0:
    print('⚠ 警告: 首次请求没有写入缓存，可能 SP 太短或缓存未生效')

# ---------- 测试 2: 相同 SP 再次请求 → 命中缓存 ----------
print('\n--- 测试 2: 第二次请求（期望 cache read/hit）---')
print('等待 2 秒确保缓存生效...')
time.sleep(2)

r2 = call_with_cache('合同中关于仲裁的条款是什么？用一句话回答。')
u2 = r2['usage']
print_usage('请求 2 (命中)', u2)

cache_write_2 = u2.get('cache_creation_input_tokens', 0)
cache_read_2 = u2.get('cache_read_input_tokens', 0)

print(f'\n验证: cache_read_input_tokens > 0 ?    {cache_read_2 > 0}  (值={cache_read_2:,})')
print(f'验证: cache_creation_input_tokens == 0 ? {cache_write_2 == 0}  (值={cache_write_2:,})')

if cache_read_2 == 0:
    print('⚠ 警告: 第二次请求没有命中缓存')

# ---------- 汇总 ----------
print('\n' + '=' * 60)
print('汇总对比:')
print(f'  请求 1: write={cache_write_1:,}  read={cache_read_1:,}  input={u1["input_tokens"]:,}  output={u1["output_tokens"]:,}')
print(f'  请求 2: write={cache_write_2:,}  read={cache_read_2:,}  input={u2["input_tokens"]:,}  output={u2["output_tokens"]:,}')

# 预期: 请求1 write>0 read=0; 请求2 write=0 read>0
# cache_read tokens 应约等于请求1的 cache_write tokens（同一段 SP）
if cache_write_1 > 0 and cache_read_2 > 0:
    print(f'\n✓ 缓存机制正常: 写入 {cache_write_1:,} tokens → 命中 {cache_read_2:,} tokens')
    if cache_read_2 == cache_write_1:
        print(f'  cache_read == cache_write ✓')
    else:
        print(f'  cache_read vs cache_write 差异: {cache_read_2 - cache_write_1:,}')
    # 计算节省
    saved = cache_read_2  # 这些 token 按 0.1x 计费而非 1x
    print(f'  第二次请求节省: {saved:,} tokens 按 cache_read 计费 (0.1x)')
elif cache_write_1 == 0:
    print('\n✗ 测试失败: 首次请求未写入缓存')
else:
    print('\n✗ 测试失败: 第二次请求未命中缓存')
