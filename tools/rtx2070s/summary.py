#!/usr/bin/env python3
"""Medians of bench_api.py runs, one column per group: summary.py DIR base new

A group is every DIR/<group>-*.json. A cell is the median (min-max) over all runs of that kind.
"""
import glob, json, os, statistics, sys


def cell(v, digits):
    if not v: return '-'
    f = f'%.{digits}f'
    return f % statistics.median(v) + (f' ({f % min(v)}-{f % max(v)})' if len(v) > 1 else '')


def main():
    folder, groups = sys.argv[1], sys.argv[2:]
    data = {g: [json.load(open(p, encoding='utf-8')) for p in sorted(glob.glob(os.path.join(folder, g + '-*.json')))] for g in groups}
    kinds = []
    for runs in data.values():
        for r in runs:
            for x in r['runs']:
                kind = 'short' if x['kind'] in ('ru', 'code', 'math', 'en') else x['kind']
                # A cached repeat has no prefill worth a rate.
                x['kind'] = kind + (' cached' if x['timings'].get('prompt_n', 0) < 16 else '')
                if x['kind'] not in kinds: kinds.append(x['kind'])
    print('| Request | Value | ' + ' | '.join(f'{g} ({len(data[g])} runs)' for g in groups) + ' |')
    print('|---|---|' + '---:|' * len(groups))
    for kind in kinds:
        pick = {g: [x for r in data[g] for x in r['runs'] if x['kind'] == kind] for g in groups}
        n = [x['timings'].get('prompt_n', 0) for v in pick.values() for x in v]
        rows = [('TTFT, s', lambda x: x['ttft'], 2), ('prefill, tok/s', lambda x: x['timings'].get('prompt_per_second'), 0),
                ('decode, tok/s', lambda x: x['timings'].get('predicted_per_second') if x['timings'].get('predicted_n', 0) >= 20 else None, 1)]
        for what, get, digits in rows:
            cells = [cell([v for v in map(get, pick[g]) if v], digits) for g in groups]
            if 'cached' in kind and 'prefill' in what or all(c == '-' for c in cells): continue
            print(f'| {kind}, {min(n)}-{max(n)} new tokens | {what} | ' + ' | '.join(cells) + ' |')
        acc = [(sum(x['timings'].get('draft_n_accepted') or 0 for x in pick[g]), sum(x['timings'].get('draft_n') or 0 for x in pick[g])) for g in groups]
        if any(b >= 20 for _, b in acc): print(f'| {kind} | drafts accepted | ' + ' | '.join(f'{100 * a / max(b, 1):.1f}% ({a}/{b})' for a, b in acc) + ' |')
    bad = {g: [x['kind'] for r in data[g] for x in r['runs'] if x.get('ok') is False] for g in groups}
    print('| checks | wrong answers | ' + ' | '.join(f"{len(bad[g])} of {sum('ok' in x for r in data[g] for x in r['runs'])}" for g in groups) + ' |')
    for k, name in (('vram_mib', 'peak VRAM of the card, MiB'), ('VmRSS_mib', 'RSS, MiB'), ('RssAnon_mib', 'of it anonymous, MiB')):
        print(f'| memory | {name} | ' + ' | '.join(cell([r['peak'][k] for r in data[g] if k in r['peak']], 0) for g in groups) + ' |')
    print('| start | s until the first reply | ' + ' | '.join(cell([r['load_s'] for r in data[g]], 1) for g in groups) + ' |')


if __name__ == '__main__': main()
