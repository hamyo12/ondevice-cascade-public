"""모의 llama-server: 실제 VLM 없이 질의·채점·측정 스크립트가 끝까지 도는지 점검한다(README '이 머신에서 확인한 것').

- GET /health, POST /v1/chat/completions 만 흉내 낸다. 이미지는 보지 않고, 요청의 grammar 범위 안에서 글자를 무작위로 고른다.
  ([A-J] 면 한 글자, [A-G] [A-E] 면 두 글자)
- --delay 초만큼 기다린 뒤 답한다. 응답에 llama-server 와 같은 이름의 timings·usage 를 넣는다.
- 모르는 인자는 무시하므로 llama-server 대신 그대로 띄울 수 있다(아래 PC 점검 예).
- 답이 무작위라 정확도 숫자는 의미가 없다. 코드가 끊기지 않고 도는지만 본다.

사용: python tests/mock_llama_server.py [--port 8080] [--delay 0.5]
PC 에서 43_pi_baseline.sh 점검: build/bin/llama-server 자리에 이 파일을 실행하는 셸 스크립트를 두고 LLAMA_DIR 로 가리킨다.
"""
import argparse
import json
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def answer(grammar):
    groups = re.findall(r'\[([A-Z])-([A-Z])\]', grammar or '[A-J]') or [('A', 'J')]
    return ''.join(chr(random.randint(ord(a), ord(b))) for a, b in groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--delay', type=float, default=0.5)
    a, _ = ap.parse_known_args()

    class H(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):  # noqa: N802
            self._send({'status': 'ok'} if self.path == '/health' else {'error': 'not found'}, 200 if self.path == '/health' else 404)

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            t0 = time.time()
            time.sleep(a.delay)
            ans = answer(body.get('grammar'))
            ms = (time.time() - t0) * 1000
            self._send(dict(choices=[dict(message=dict(role='assistant', content=ans))],
                            timings=dict(prompt_n=260, prompt_ms=round(ms * 0.95, 1), predicted_n=len(ans), predicted_ms=round(ms * 0.05, 1)),
                            usage=dict(prompt_tokens=260, completion_tokens=len(ans)), model='mock'))

        def log_message(self, *args):
            pass

    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == '__main__':
    main()
