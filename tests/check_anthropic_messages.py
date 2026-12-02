"""从实际 HTTP 消息与 SSE 事件重建 Anthropic 内容块，验证工具闭环。"""
import argparse
import http.client
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', required=True)
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--port', type=int, default=8080)
args = parser.parse_args()


def request(payload, status=200, version='2023-06-01'):
    conn = http.client.HTTPConnection(args.host, args.port, timeout=180)
    headers = {'Content-Type': 'application/json'}
    if version:
        headers['anthropic-version'] = version
    conn.request('POST', '/v1/messages', json.dumps(payload), headers)
    resp = conn.getresponse()
    assert resp.status == status, (resp.status, resp.read())
    if resp.headers['Content-Type'] != 'text/event-stream':
        message = json.load(resp)
    else:
        events = []
        for line in resp:
            if line.startswith(b'event: '):
                kind = line[7:].strip().decode()
            if line.startswith(b'data: '):
                e = json.loads(line[6:])
                assert e['type'] == kind
                events.append(e)
        assert [events[0]['type'], events[-2]['type'], events[-1]['type']] == ['message_start','message_delta','message_stop']
        message = events[0]['message']
        assert message['content'] == [] and message['stop_reason'] is None
        block = None
        for e in events[1:-2]:
            assert e['index'] == len(message['content'])
            if e['type'] == 'content_block_start':
                assert block is None
                block, partial = e['content_block'], ''
            elif e['type'] == 'content_block_delta':
                d = e['delta']
                if d['type'] == 'text_delta':
                    block['text'] += d['text']
                else:
                    assert d['type'] == 'input_json_delta'
                    partial += d['partial_json']
            else:
                assert e['type'] == 'content_block_stop' and block is not None
                if block['type'] == 'tool_use':
                    block['input'] = json.loads(partial)
                message['content'].append(block)
                block = None
        assert block is None
        message.update(events[-2]['delta'])
        message['usage'].update(events[-2]['usage'])
    conn.close()
    if status == 200:
        assert message['id'].startswith('msg_') and message['type'] == 'message'
    else:
        assert message['type'] == 'error' and message['error']['message']
    return message


fixture = json.loads((Path(__file__).resolve().parents[1]/'testdata/chat/weather-request.json').read_text())
f = fixture['tools'][0]['function']
base = dict(model=args.model, max_tokens=96, temperature=0, messages=fixture['messages'],
            tools=[dict(name=f['name'],description=f['description'],input_schema=f['parameters'])])
first = request(base)
streamed = request(dict(base, stream=True))
for m in (first, streamed):
    assert m['stop_reason'] == 'tool_use' and m['stop_sequence'] is None
    call, = [b for b in m['content'] if b['type']=='tool_use']
    assert call['name']=='weather' and call['input']=={'city':'杭州'} and call['id'].startswith('toolu_')
assert first['usage'] == streamed['usage']
base['messages'].extend([{'role':'assistant','content':streamed['content']},
                         {'role':'user','content':[{'type':'tool_result','tool_use_id':call['id'],'content':'杭州当前晴，18°C。'}]}])
answer = request(base)
streamed = request(dict(base, stream=True))
assert answer['stop_reason'] == streamed['stop_reason'] == 'end_turn'
assert answer['content'] == streamed['content'] and answer['usage'] == streamed['usage']
text = ''.join(b['text'] for b in answer['content'] if b['type']=='text')
assert '18' in text
print('工具调用、结果回填和 SSE 内容块对拍通过。',flush=True)
stop = text[:3]
for stream in (True,False):
    stopped = request(dict(base, stream=stream, stop_sequences=[stop]))
    assert stopped['stop_reason']=='stop_sequence' and stopped['stop_sequence']==stop
    assert not any(b.get('text') for b in stopped['content'])
assert request(dict(base, max_tokens=1))['stop_reason']=='max_tokens'
for bad in [dict(base, model='unknown'),dict(base,messages=[{'role':'user','content':[{'type':'image'}]}]),dict(base,max_tokens=0),dict(base,tool_choice={'type':'any'})]:
    status=404 if bad['model']=='unknown' else 400
    assert request(bad,status)['error']['type']==('not_found_error' if status==404 else 'invalid_request_error')
assert request(base,400,version=None)['error']['type']=='invalid_request_error'
print('停止序列、截断、版本头和错误格式通过。')
