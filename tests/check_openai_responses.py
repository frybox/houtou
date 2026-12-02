"""在真实 Qwen3.5 服务上验证 Responses 工具往返、事件生命周期和状态存取。"""
import argparse
import http.client
import json
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--port', type=int, default=8080)
parser.add_argument('--model', required=True)
args = parser.parse_args()


def request(payload=None, method='POST', suffix='', status=200):
    conn = http.client.HTTPConnection(args.host, args.port, timeout=180)
    conn.request(method, '/v1/responses' + suffix, json.dumps(payload) if payload else None,
                 {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    assert resp.status == status, (resp.status, resp.read())
    if resp.headers['Content-Type'] == 'text/event-stream':
        events = []
        for line in resp:
            if line.startswith(b'event: '):
                name = line[7:].strip().decode()
            if line.startswith(b'data: '):
                event = json.loads(line[6:])
                assert event['type'] == name and event['sequence_number'] == len(events)
                events.append(event)
        assert events[0]['type'] == 'response.created' and events[1]['type'] == 'response.in_progress'
        assert events[-1]['type'] in ('response.completed', 'response.incomplete')
        result = events[-1]['response']
        done = [e['item'] for e in events if e['type'] == 'response.output_item.done']
        assert done == result['output']
        for index, item in enumerate(done):
            deltas = [e['delta'] for e in events if e.get('output_index') == index and 'delta' in e]
            assert ''.join(deltas) == (item['arguments'] if item['type'] == 'function_call' else item['content'][0]['text'])
    else:
        result = json.load(resp)
    conn.close()
    return result


fixture = json.loads((Path(__file__).resolve().parents[1] / 'testdata/chat/weather-request.json').read_text())
base = {'model': args.model, 'temperature': 0, 'max_output_tokens': 96}
user = fixture['messages'][0]
tool = {'type': 'function', **fixture['tools'][0]['function']}
first = request(dict(base, input=user['content'], tools=[tool], stream=True, metadata={'case':'weather'}))
assert first['status'] == 'completed' and first['metadata'] == {'case':'weather'}
call, = [item for item in first['output'] if item['type'] == 'function_call']
assert call['id'] != call['call_id'] and call['name'] == 'weather' and json.loads(call['arguments']) == {'city':'杭州'}
assert request(method='GET', suffix='/'+first['id']) == first
print('流式工具调用和已存响应读取通过。', flush=True)
result = {'type':'function_call_output','call_id':call['call_id'],'output':'杭州当前晴，18°C。'}
second = request(dict(base, previous_response_id=first['id'], input=[result], tools=[tool], store=False))
answer = ''.join(i['content'][0]['text'] for i in second['output'] if i['type']=='message')
assert '18' in answer and second['previous_response_id']==first['id']
request(method='GET', suffix='/'+second['id'], status=404)
replay = request(dict(base, input=[user,*first['output'],result], tools=[tool], stream=True, store=False))
assert answer == ''.join(i['content'][0]['text'] for i in replay['output'] if i['type']=='message')
assert replay['usage'] == second['usage']
print('previous_response_id 续轮和显式历史重放的正文与用量一致。', flush=True)
short = request(dict(base, input=[{'role':'user','content':[{'type':'input_text','text':'写一首长诗。'}]}], max_output_tokens=1, stream=True, store=False))
assert short['status']=='incomplete' and short['incomplete_details']['reason']=='max_output_tokens'
for bad in [{'input':[result]}, {'input':[{'role':'user','content':[{'type':'input_image'}]}]}, {'input':'test','tools':[{'type':'web_search'}]}]:
    assert 'error' in request(dict(base,**bad),status=400)
assert request(method='DELETE',suffix='/'+first['id'])['deleted']
request(dict(base, input='继续', previous_response_id=first['id']),status=404)
print('截断、错误请求、store=false 和删除通过。')
