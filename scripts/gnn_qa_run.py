#!/usr/bin/env python3
"""QA stage of the thorough GNN test (docs/gnn-semantic-edges.md). `run` is standalone (standard library only): copy it
with prompts.jsonl and judge.json to the machine that serves Qwen2.5-7B-Instruct with vLLM. Resumable.

    python gnn_qa_run.py run --prompts prompts.jsonl --judge judge.json --out answers.jsonl [--limit 20]
    python scripts/gnn_qa_run.py export-judge DIR      # here: judge prompt from memory/llm_judge.py -> DIR/judge.json
    python scripts/gnn_qa_run.py summary answers.jsonl # here: verdict
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = 'Qwen/Qwen2.5-7B-Instruct'


def chat(url, messages, fmt):
    body = json.dumps({'model': MODEL, 'messages': messages, 'temperature': 0.0, 'max_tokens': 1000,
                       'response_format': {'type': fmt}}).encode()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url + '/chat/completions', body, {'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)['choices'][0]['message']['content']
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3)


def one(url, judge, r):
    pred = chat(url, [{'role': 'user', 'content': r['prompt']}], 'text').strip()
    msg = [{'role': 'system', 'content': judge['system']},
           {'role': 'user', 'content': judge['user'].format(question=r['question'], gold_answer=r['gold'], generated_answer=pred)}]
    score = max(0.0, min(1.0, float(json.loads(chat(url, msg, 'json_object')).get('score', 0.0))))
    return {**{k: r[k] for k in ('id', 'arm', 'conv', 'q', 'category', 'question', 'gold', 'recall')},
            'prediction': pred, 'judge': score}


def run(a):
    judge = json.load(open(a.judge))
    rows = [json.loads(l) for l in open(a.prompts)]
    rows.sort(key=lambda r: (r['conv'], r['q'], r['arm']))        # all arms of a question together
    if a.limit:
        rows = rows[:a.limit]
    done = {json.loads(l)['id'] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo, t0, failed = [r for r in rows if r['id'] not in done], time.time(), 0
    print(f'{len(rows)} prompts, {len(done)} done, {len(todo)} to do', flush=True)
    with ThreadPoolExecutor(a.workers) as pool, open(a.out, 'a') as f:
        jobs = {pool.submit(one, a.url, judge, r): r['id'] for r in todo}
        for n, j in enumerate(as_completed(jobs), 1):
            try:
                f.write(json.dumps(j.result()) + '\n')
                f.flush()
            except Exception as e:
                failed += 1
                print(f'FAILED {jobs[j]}: {e}', flush=True)
            if n % 200 == 0:
                print(f'{n}/{len(todo)}, {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left', flush=True)
    print(f'finished in {(time.time() - t0) / 60:.1f} min, {failed} failed (rerun to retry them)', flush=True)
    sys.exit(1 if failed else 0)


def export_judge(a):
    import inspect, re
    os.environ.setdefault('OPENAI_API_KEY', 'unused')
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from memory import llm_judge
    system = re.search(r'"role": "system",\s*"content": "([^"]+)"', inspect.getsource(llm_judge.evaluate_llm_judge)).group(1)
    json.dump({'system': system, 'user': llm_judge.ACCURACY_PROMPT}, open(os.path.join(a.dir, 'judge.json'), 'w'), indent=1)
    print('system prompt:', system)


def summary(a):
    import numpy as np
    rows = [json.loads(l) for l in open(a.file)]
    by = {(r['arm'], r['conv'], r['q']): r for r in rows}
    keys = sorted(k[1:] for k in by if k[0] == 'stock')
    col = lambda arm, f: np.array([by[(arm,) + k][f] for k in keys], float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    conv = np.array([k[0] for k in keys])
    cidx = rng.integers(0, 10, (10000, 10))
    def ci(d):
        s, m = np.array([d[conv == c].sum() for c in range(10)]), np.array([(conv == c).sum() for c in range(10)])
        return (*np.percentile(d[idx].mean(1), [2.5, 97.5]), *np.percentile(s[cidx].sum(1) / m[cidx].sum(1), [2.5, 97.5]))
    base, cat = col('stock', 'judge'), col('stock', 'category')
    print(f"{len(rows)} answers, {len(keys)} questions\n{'arm':6s} {'judge':>6s} {'vs stock':>8s}  {'95% CI (deciding)':19s} "
          f"{'95% CI by conv.':19s} {'W/L/T':>13s} {'not found':>9s}  by category 1/2/3/4          verdict")
    J = {}
    for arm in ('stock', 'mlp', 'gcn', 'gat'):
        if any((arm,) + k not in by for k in keys):
            print(arm, 'incomplete')
            continue
        J[arm] = j = col(arm, 'judge')
        nf = np.mean(['information not found' in by[(arm,) + k]['prediction'].lower() for k in keys])
        cats = ' '.join(f'{j[cat == c].mean():.3f}' for c in (1, 2, 3, 4))
        d = j - base
        lo, hi, clo, chi = ci(d)
        txt = '' if arm == 'stock' else f'[{lo:+.3f}, {hi:+.3f}]'
        ctx = '' if arm == 'stock' else f'[{clo:+.3f}, {chi:+.3f}]'
        wlt = '' if arm == 'stock' else f'{(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}'
        verdict = '(baseline)' if arm == 'stock' else 'PASS' if d.mean() >= 0.02 and lo > 0 else 'fail'
        print(f"{arm:6s} {j.mean():6.3f} {d.mean():+8.3f}  {txt:19s} {ctx:19s} {wlt:>13s} {nf:9.1%}  {cats}  {verdict}")
    for arm in ('gcn', 'gat'):
        if arm in J and 'mlp' in J:
            d = J[arm] - J['mlp']
            print(f"{arm} vs mlp {d.mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    for x in ('prompts', 'judge', 'out'):
        p.add_argument('--' + x, required=True)
    p.add_argument('--url', default='http://localhost:8000/v1')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--limit', type=int)
    sub.add_parser('export-judge').add_argument('dir')
    sub.add_parser('summary').add_argument('file')
    a = ap.parse_args()
    {'run': run, 'export-judge': export_judge, 'summary': summary}[a.cmd](a)
