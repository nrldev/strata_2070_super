#!/usr/bin/env python3
"""Reproducible measurements of one server configuration over the HTTP API.

    bench_api.py --bin ./rustingstrata --model M.gguf --name base --suites short,edit,tools,agent30,32k,240k -- --ctx 262144 ...

Everything after `--` goes to `rustingstrata serve`; `--env K=V` (repeatable) sets engine switches. The script starts its
own server on 127.0.0.1, with its own cache folder: a copy of `--seed` (the expert profile and the compiled kernels, by
default the user's cache), so that every configuration starts from the same expert placement. Requests are greedy. Results
go to `--out`/NAME.json. Only one GPU job may run at a time.

Suites: short (4 prompts, 300 tokens, twice), edit (a file returned with docstrings), tools (two tool calls), NNk (a document
of about NN thousand tokens with two facts to find, then a cached follow-up), agentNN (an NN K context, then five turns that
each add ~2.8K tokens of tool output).
"""
import argparse, glob, json, os, shutil, statistics, subprocess, sys, tempfile, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHORT = [
    ('ru', 'Объясни подробно, почему появляется радуга и чем отличается первичная радуга от вторичной.'),
    ('code', 'Напиши на Python класс LRU-кэша с методами get и put за O(1), без OrderedDict, с двусвязным списком, и три теста.'),
    ('math', 'В корзине было 17 яблок. Пять съели, затем добавили 8 и разделили поровну между четырьмя людьми. Сколько яблок получил каждый? Покажи вычисление.'),
    ('en', 'Write a detailed comparison of TCP and UDP for a junior engineer, with trade-offs and examples.'),
]
EDIT = '''import csv
def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({"name": r["name"], "age": int(r["age"]), "city": r["city"]})
    return rows
def average_age(rows):
    total = 0
    for r in rows:
        total += r["age"]
    return total / len(rows)
def by_city(rows):
    out = {}
    for r in rows:
        out.setdefault(r["city"], []).append(r)
    return out
def oldest(rows):
    best = None
    for r in rows:
        if best is None or r["age"] > best["age"]:
            best = r
    return best
'''


def tool(name, about, props):
    return {'type': 'function', 'function': {'name': name, 'description': about, 'parameters': {
        'type': 'object', 'properties': props, 'required': list(props)}}}


TOOLS = [tool('get_weather', 'Current weather for a city', {'city': {'type': 'string'}, 'unit': {'type': 'string', 'enum': ['c', 'f']}}),
         tool('read_file', 'Read a file', {'path': {'type': 'string'}})]


class Server:
    """`rustingstrata serve` with a private cache, and the peak of its memory use."""

    def __init__(self, a, env):
        self.tmp = tempfile.mkdtemp(prefix='strata-bench-')
        cache = os.path.join(self.tmp, 'cache')
        if os.path.isdir(a.seed): shutil.copytree(a.seed, os.path.join(cache, 'rusting_strata'))
        os.makedirs(cache, exist_ok=True)
        self.url = f'http://127.0.0.1:{a.port}'
        self.log = os.path.join(a.out, a.name + '.log')
        with open(self.log, 'w') as log:
            self.p = subprocess.Popen([os.path.abspath(a.bin), 'serve', '--model', os.path.abspath(a.model), '--gpu', '--backend', 'cuda',
                                       '--addr', f'127.0.0.1:{a.port}', '--verbose', *a.flags], stdout=log, stderr=log, cwd=self.tmp,
                                      env={**os.environ, **env, 'XDG_CACHE_HOME': cache, 'XDG_DATA_HOME': self.tmp})
        self.peak, self.on = {}, True
        threading.Thread(target=self.watch, daemon=True).start()
        t0 = time.time()
        while True:
            try: urllib.request.urlopen(self.url + '/health', timeout=2); break
            except Exception:
                if self.p.poll() is not None or time.time() - t0 > 300: raise SystemExit('the server did not start: ' + open(self.log).read()[-1500:])
                time.sleep(0.3)
        # /health answers during the load; a request waits for the model.
        self.ask([{'role': 'user', 'content': 'Привет! Назови три цвета.'}], 64)
        self.load = time.time() - t0

    def watch(self):
        while self.on:
            try:
                used = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'])
                now = {'vram_mib': int(used.split()[0])}
                status = open(f'/proc/{self.p.pid}/status').read()
                for k in ('VmRSS', 'RssAnon'): now[k + '_mib'] = int(status.split(k + ':')[1].split()[0]) // 1024
                for k, v in now.items(): self.peak[k] = max(self.peak.get(k, 0), v)
            except Exception: pass
            time.sleep(1)

    def ask(self, messages, max_tokens, **kw):
        body = {'model': 'q', 'temperature': 0, 'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': max_tokens,
                'reasoning_effort': 'off', 'chat_template_kwargs': {'enable_thinking': False}, 'messages': messages, **kw}
        req = urllib.request.Request(self.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        t0, first, text, calls, timings = time.time(), None, '', '', {}
        with urllib.request.urlopen(req, timeout=1800) as f:
            for line in f:
                if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]': continue
                d = json.loads(line[6:]); timings = d.get('timings') or timings
                for c in d.get('choices', []):
                    delta = c.get('delta', {})
                    if (delta.get('content') or delta.get('tool_calls')) and first is None: first = time.time() - t0
                    text += delta.get('content') or ''
                    for t in delta.get('tool_calls') or []: calls += (t['function'].get('name') or '') + (t['function'].get('arguments') or '')
        return {'text': text, 'tools': calls, 'ttft': first, 'timings': timings}

    def stop(self):
        self.on = False; self.p.terminate()
        try: self.p.wait(30)
        except subprocess.TimeoutExpired: self.p.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


def long_text(ktok):
    """About `ktok` thousand tokens of this repository's docs with a fact at 7% and another at 55%."""
    fill = '\n\n'.join(open(p, encoding='utf-8').read() for p in sorted(glob.glob(os.path.join(ROOT, 'docs', '*.md'))) if 'RTX2070S' not in p)
    n = int(ktok * 2550)
    body = (fill * (n // len(fill) + 1))[:n]
    a, b = int(n * 0.07), int(n * 0.55)
    return (body[:a] + '\n\nВАЖНО: кодовое слово проекта «Север» — ЛАЗУРИТ-7391.\n\n' + body[a:b]
            + '\n\nNOTE: the maintenance port of node K-17 is 48213.\n\n' + body[b:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bin', required=True); p.add_argument('--model', required=True); p.add_argument('--name', required=True)
    p.add_argument('--suites', default='short,edit,tools'); p.add_argument('--env', action='append', default=[])
    p.add_argument('--port', type=int, default=28999); p.add_argument('--out', default='bench-results')
    p.add_argument('--seed', default=os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'rusting_strata'))
    p.add_argument('flags', nargs='*')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = dict(e.split('=', 1) for e in a.env)
    s = Server(a, env)
    runs = []

    def add(kind, r, **kw):
        t = r['timings']; runs.append({'kind': kind, **r, **kw})
        print(f"{a.name:12} {kind:9} ttft {r['ttft'] or 0:7.2f} s  prefill {t.get('prompt_n', 0):6} at {t.get('prompt_per_second', 0):7.1f}  "
              f"decode {t.get('predicted_n', 0):4} at {t.get('predicted_per_second', 0):6.1f}  drafts {t.get('draft_n_accepted')}/{t.get('draft_n')} {kw or ''}", flush=True)
        return r

    user = lambda c: {'role': 'user', 'content': c}
    try:
        for suite in a.suites.split(','):
            if suite == 'short':
                for rep in range(2):
                    for kind, q in SHORT: add(kind, s.ask([user(q)], 300))
            elif suite == 'edit':
                q = 'Верни этот файл целиком, добавив к каждой функции docstring на одну строку, больше ничего не меняя:\n```python\n' + EDIT + '```'
                for rep in range(2): add('edit', s.ask([user(q)], 450))
            elif suite == 'tools':
                r = s.ask([user('Какая сейчас погода в Казани в цельсиях?')], 200, tools=TOOLS)
                add('tool1', r, ok='get_weather' in r['tools'] and ('Казан' in r['tools'] or 'Kazan' in r['tools']))
                r = s.ask([user('Прочитай файл /etc/hostname')], 200, tools=TOOLS)
                add('tool2', r, ok='read_file' in r['tools'] and '/etc/hostname' in r['tools'])
            elif suite.startswith('agent'):
                code = open(os.path.join(ROOT, 'src', 'expert_cache.rs'), encoding='utf-8').read()
                msgs = [user(long_text(int(suite[5:])) + '\n\nЭто контекст проекта. Ответь одним словом: готово.')]
                r = add(suite, s.ask(msgs, 8))
                for t in range(5):
                    msgs += [{'role': 'assistant', 'content': r['text']}, user('Вывод инструмента read_file:\n```rust\n' + code[t * 9000:(t + 1) * 9000]
                             + '\n```\nКоротко, списком: что делает каждая функция в этом фрагменте?')]
                    r = add('turn', s.ask(msgs, 200))
            elif suite.endswith('k'):
                msgs = [user(long_text(int(suite[:-1])) + '\n\nОтветь по документу выше: 1) какое кодовое слово проекта «Север»? 2) какой maintenance port '
                             'у узла K-17? Затем в 5 предложениях опиши, о чём документ.')]
                r = s.ask(msgs, 256); add(suite, r, ok='ЛАЗУРИТ-7391' in r['text'] and '48213' in r['text'])
                msgs += [{'role': 'assistant', 'content': r['text']}, user('Повтори кодовое слово и порт одной строкой.')]
                r = s.ask(msgs, 64); add(suite + '+turn', r, ok='7391' in r['text'] and '48213' in r['text'])
            else: raise SystemExit(f'unknown suite {suite}')
    finally:
        s.stop()
        with open(os.path.join(a.out, a.name + '.json'), 'w', encoding='utf-8') as f:
            json.dump({'name': a.name, 'flags': a.flags, 'env': env, 'peak': s.peak, 'load_s': s.load, 'runs': runs}, f, ensure_ascii=False, indent=1)
        dec = [r['timings']['predicted_per_second'] for r in runs if r['kind'] in dict(SHORT)]
        if dec: print(f'{a.name:12} short prompts: decode median {statistics.median(dec):.1f} tok/s ({min(dec):.1f}-{max(dec):.1f})')
        print(a.name, 'peak', s.peak, 'load', round(s.load, 1), 's')


if __name__ == '__main__': main()
