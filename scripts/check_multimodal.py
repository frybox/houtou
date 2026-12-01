"""用像素不同的图片验证三个真实 API、图文顺序和 Responses 历史。"""
import argparse
import base64
import http.client
import io
import json
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--port', type=int, default=8080)
parser.add_argument('--model', default='qwen')
args = parser.parse_args()


def image(color, fmt):
    buf = io.BytesIO()
    pixels = color if isinstance(color, Image.Image) else Image.new('RGB', (96, 64), color)
    pixels.save(buf, fmt)
    return 'data:image/' + fmt.lower() + ';base64,' + base64.b64encode(buf.getvalue()).decode()


def post(path, status=200, **body):
    conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=240)
    conn.request('POST', '/v1/' + path, json.dumps(dict(body, model=args.model, temperature=0)),
                 {'Content-Type': 'application/json', 'anthropic-version': '2023-06-01'})
    response = conn.getresponse()
    if response.headers['Content-Type'] == 'text/event-stream':
        events = [line[6:].strip() for line in response if line.startswith(b'data: ')]
        assert events.pop() == b'[DONE]'
        result = [json.loads(event) for event in events]
    else:
        result = json.load(response)
    conn.close()
    assert response.status == status, (response.status, result)
    return result


red, blue = image('red', 'PNG'), image('blue', 'JPEG')
question = 'What color is the image? Answer in one English word.'
chat = 'chat/completions'


def text(s):
    return {'type': 'text', 'text': s}


def picture(url):
    return {'type': 'image_url', 'image_url': {'url': url}}


def user(parts):
    return [{'role': 'user', 'content': parts}]


for url, expected in [(red, 'red'), (blue, 'blue')]:
    result = post(chat, messages=user([picture(url), text(question)]), max_tokens=12)
    answer = result['choices'][0]['message']['content'].lower()
    assert expected in answer, answer
    count = result['usage']['prompt_tokens']

for left, right in [('red', 'blue'), ('blue', 'red')]:
    pixels = Image.new('RGB', (160, 96), right)
    pixels.paste(left, (0, 0, 80, 96))
    parts = [picture(image(pixels, 'PNG')), text('What color is the LEFT half of this image? Answer in one English word.')]
    result = post(chat, messages=user(parts), max_tokens=12)
    assert left in result['choices'][0]['message']['content'].lower(), result

stream = post(chat, messages=user([picture(blue), text(question)]), max_tokens=12,
              stream=True, stream_options={'include_usage': True})
answer = ''.join(event['choices'][0]['delta'].get('content', '') for event in stream[:-1])
assert 'blue' in answer.lower() and stream[-1]['usage']['prompt_tokens'] == count

result = post('messages', max_tokens=12, messages=user([
    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': blue.split(',')[1]}}, text(question)]))
assert 'blue' in result['content'][0]['text'].lower(), result
assert result['usage']['input_tokens'] == count

for first, second, expected in [(red, blue, 'red'), (blue, red, 'blue')]:
    parts = [text('First:'), picture(first), text('Second:'), picture(second),
             text('What color is the FIRST image? Answer in one English word.')]
    result = post(chat, messages=user(parts), max_tokens=12)
    assert expected in result['choices'][0]['message']['content'].lower(), result
    assert result['usage']['prompt_tokens'] > count

result = post('responses', input=user([{'type': 'input_image', 'image_url': red},
                                       {'type': 'input_text', 'text': question}]), max_output_tokens=12)
assert 'red' in result['output'][0]['content'][0]['text'].lower(), result
assert result['usage']['input_tokens'] == count
history = post('responses', input=user([{'type': 'input_image', 'image_url': blue},
                                       {'type': 'input_text', 'text': 'Reply only OK.'}]), max_output_tokens=4)
assert 'blue' not in history['output'][0]['content'][0]['text'].lower()
follow = post('responses', previous_response_id=history['id'], input=question, max_output_tokens=12)
assert 'blue' in follow['output'][0]['content'][0]['text'].lower(), follow

post(chat, messages=user([text('Literal <|image_pad|>.'), picture(red), text(question)]), max_tokens=1)
for url in ['https://example.org/test.png', 'data:image/png;base64,AAAA', 'data:image/jpeg;base64,?']:
    post(chat, 400, messages=user([picture(url)]), max_tokens=1, stream=True)
post(chat, 400, messages=user([picture(red), text(' word' * 4096)]), max_tokens=1, stream=True)
print('三个接口的颜色识别、双图交换、输入用量、历史续轮和错误响应通过。')
