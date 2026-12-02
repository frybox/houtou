"""对运行中的 houtou serve 验证 OpenAI 工具往返、增量输出和错误响应。"""
import argparse
import http.client
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--port', type=int, default=8080)
parser.add_argument('--model', required=True)
args = parser.parse_args()


def request(payload, status=200, path='/v1/chat/completions'):
    conn = http.client.HTTPConnection(args.host, args.port, timeout=180)
    conn.request('POST', path, json.dumps(payload), {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    assert resp.status == status, (resp.status, resp.read())
    if resp.headers['Content-Type'] == 'text/event-stream':
        events = [line[6:].strip() for line in resp if line.startswith(b'data: ')]
        assert events.pop() == b'[DONE]'
        result = [json.loads(event) for event in events]
        assert len({event['id'] for event in result}) == 1
        assert result[0]['choices'][0]['delta']['role'] == 'assistant'
    else:
        result = json.load(resp)
    conn.close()
    return result


base = json.loads((Path(__file__).resolve().parents[1] / 'testdata/chat/weather-request.json').read_text())
del base['enable_thinking']
base.update(model=args.model, temperature=0, max_completion_tokens=96)
first = request(base)
choice = first['choices'][0]
assert choice['finish_reason'] == 'tool_calls'
message = choice['message']
call, = message['tool_calls']
assert call['function']['name'] == 'weather'
assert json.loads(call['function']['arguments']) == {'city': '杭州'}
stream = request(dict(base, stream=True, stream_options={'include_usage': True}))
assert stream[-1]['usage'] == first['usage'] and stream[-1]['choices'] == []
assert stream[-2]['choices'][0]['finish_reason'] == 'tool_calls'
stream_call, = [c for evt in stream[:-1] for c in evt['choices'][0]['delta'].get('tool_calls', [])]
assert stream_call['index'] == 0 and stream_call['function'] == call['function']
base['messages'].extend([message, {'role': 'tool', 'tool_call_id': call['id'], 'content': '杭州当前晴，18°C。'}])
answer = request(base)['choices'][0]
assert answer['finish_reason'] == 'stop' and '18' in answer['message']['content']
stream = request(dict(base, stream=True))
assert stream[-1]['choices'][0]['finish_reason'] == 'stop'
assert ''.join(e['choices'][0]['delta'].get('content', '') for e in stream) == answer['message']['content']
assert request(dict(base, max_completion_tokens=1))['choices'][0]['finish_reason'] == 'length'
stop = answer['message']['content'][:3]
assert request(dict(base, stop=stop))['choices'][0]['message']['content'] == ''
stopped = request(dict(base, stop=[stop], stream=True))
assert stopped[-1]['choices'][0]['finish_reason'] == 'stop'
assert ''.join(e['choices'][0]['delta'].get('content','') for e in stopped) == ''
for invalid, status in [(dict(base, model='absent'),404), (dict(base, messages=[]),400),
                        (dict(base, tool_choice='required'),400), (dict(base, messages=[{'role':'user','content':[{'type':'image_url'}]}]),400)]:
    assert 'error' in request(invalid, status)
assert 'error' in request(base, 404, '/v1/absent')
print('工具及正文的流式/非流式响应一致，usage、截断和错误路径通过。')
