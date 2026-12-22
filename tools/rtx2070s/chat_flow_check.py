#!/usr/bin/env python3
"""A chat flow that extends, rewinds, replaces and edits cached context, with a fact to find in every request.

    chat_flow_check.py --bin ./rustingstrata --model M.gguf --name flow --env STRATA_KVC=1 --env STRATA_KVC_CHECK=1 \\
        --env STRATA_NO_GRAPH=1 -- --ctx 262144 --kv q4 --kv-host all ...

With STRATA_KVC_CHECK=1 (needs STRATA_NO_GRAPH=1) the engine also runs every cached attention without its K/V block cache and
compares the bits; the script then reports what the log says. The exit code is 1 when an answer or a value is wrong.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_api import ROOT, Server, long_text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bin', required=True); p.add_argument('--model', required=True); p.add_argument('--name', default='flow')
    p.add_argument('--env', action='append', default=[]); p.add_argument('--port', type=int, default=28998); p.add_argument('--out', default='bench-results')
    p.add_argument('--seed', default=os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'rusting_strata'))
    p.add_argument('flags', nargs='*')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    s = Server(a, dict(e.split('=', 1) for e in a.env))
    user, reply = (lambda c: {'role': 'user', 'content': c}), (lambda c: {'role': 'assistant', 'content': c})
    bad = 0

    def with_facts(text, facts):
        n, k = len(text), len(facts) + 1
        return ''.join(text[n * i // k:n * (i + 1) // k] + (f'\n\n{facts[i]}\n\n' if i < len(facts) else '') for i in range(k))

    def check(what, messages, want, n=80):
        nonlocal bad
        r = s.ask(messages, n)
        good = all(w in r['text'] for w in want)
        bad += not good
        print(f"{'ok ' if good else 'BAD'} {what:32} {r['timings'].get('prompt_n')} new tokens -> {r['text'][:60]!r}", flush=True)
        return r['text']

    a_doc = with_facts(long_text(9), ['Код объекта «Альфа»: 58217.', 'Код объекта «Бета»: 90466.', 'Код объекта «Гамма»: 31870.'])
    a_edit = a_doc.replace('90466', '44129')
    b_doc = with_facts(open(os.path.join(ROOT, 'src', 'expert_cache.rs'), encoding='utf-8').read()[:20000], ['// build tag: QUARTZ-55', '// owner id: 7741-LK'])
    code = lambda name: f'\n\nКакой код у объекта «{name}»? Ответь только числом.'
    try:
        m = [user(a_doc + code('Альфа'))]
        r = check('A: new document', m, ['58217'])
        m += [reply(r), user('А у «Беты»? Только число.')]
        r = check('A: next turn', m, ['90466'])
        check('A: rewound, another question', [user(a_doc + code('Гамма'))], ['31870'])
        m += [reply(r)]
        check('A: a long reply', m + [user('Перечисли все три объекта и их коды, затем подробно опиши документ.')], ['58217', '90466', '31870'], 250)
        check('B: another document', [user(b_doc + '\n\nWhat is the build tag in the file? Answer with the tag only.')], ['QUARTZ-55'])
        check('C: a short prompt', [user('Сколько будет 17*3? Только число.')], ['51'])
        check('A: back to the first chat', m + [user('Повтори код «Альфы». Только число.')], ['58217'])
        check('A: edited in the middle', [user(a_edit + code('Бета'))], ['44129'])
        check('A: the old middle again', [user(a_doc + code('Бета'))], ['90466'])
        check('B: another question', [user(b_doc + '\n\nWhat is the owner id in the file? Answer with the id only.')], ['7741-LK'])
    finally:
        s.stop()
    lines = [l for l in open(s.log) if 'STRATA_KVC_CHECK' in l]
    wrong = [l for l in lines if ' 0 values differ' not in l]
    if lines: print('K/V block cache:', (wrong or lines)[-1].strip())
    print('wrong answers:', bad)
    sys.exit(1 if bad or wrong else 0)


if __name__ == '__main__': main()
