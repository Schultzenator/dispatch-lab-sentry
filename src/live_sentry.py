"""Run the same DispatchLab experiment with REAL Sentry transport (DSN from env).

No cloud model calls; local ONNX inference only. Sends agent traces (model calls,
tool calls, token usage) to Sentry. Writes local predictions/summary.
"""
import json, os, sys, time
from pathlib import Path
import sentry_sdk as sdk

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent))
from lab import Router, record, orders, tools, join, corpus, MODEL, FILES  # noqa: E402

def main(out):
    dsn = os.environ.get('SENTRY_DSN', '').strip()
    if not dsn.startswith('https://') or '@' not in dsn:
        raise SystemExit('SENTRY_DSN required')
    sdk.init(
        dsn=dsn,
        stream_gen_ai_spans=False, default_integrations=False,
        auto_enabling_integrations=False, traces_sample_rate=1.0,
        send_default_pii=False, server_name='synthetic-dispatchlab',
        release='dispatchlab-2-sentry', environment='hackathon-sentry-2026-12',
        traces_sampler=lambda ctx: 1.0 if ctx and ctx.get('transaction_context', {}).get('op') == 'gen_ai.invoke_agent' else 0.0,
    )
    out = Path(out); out.mkdir(exist_ok=False)
    router = Router(); rows = []; predictions = []
    for b in range(24):
        data = orders(b); ids = list(data); answers = []; start = time.perf_counter()
        with sdk.start_transaction(op='gen_ai.invoke_agent', name='DispatchLab.route') as tx:
            tx.set_data('gen_ai.agent.name', 'DispatchLab'); tx.set_data('lab.batch', b)
            for i, (text, truth) in data.items():
                k = router.call(text)
                with sdk.start_span(op='gen_ai.execute_tool', name=k) as sp:
                    sp.set_data('gen_ai.tool.name', k); sp.set_data('lab.parcel', i)
                    v = tools[k](i); answers.append((i, v)); predictions.append(dict(id=i, item=text, predicted=v, truth=truth))
            for mode in ['ordered', 'swap', 'shuffle']:
                seq = list(answers)
                if mode == 'swap': seq[1], seq[5] = seq[5], seq[1]
                if mode == 'shuffle': __import__('random').Random(100 + b).shuffle(seq)
                for fixed in [False, True]:
                    with sdk.start_span(op='batch.join', name=('by ID' if fixed else 'by position')) as sp:
                        result = join(ids, seq, fixed); wrong_id = sum(result[i].split('/')[1] != i for i in ids)
                        wrong_total = sum(result[i] != data[i][1] for i in ids)
                        sp.set_data('lab.wrong_id', wrong_id); sp.set_data('lab.wrong_total', wrong_total)
                        rows.append(dict(batch=b, mode=mode, fixed=fixed, wrong_id=wrong_id, wrong_total=wrong_total, trace=tx.trace_id))
        predictions[-1]['batch_ms'] = round((time.perf_counter() - start) * 1000, 3)
    n = len(router.tokens); tokens = sum(router.tokens)
    sdk.flush(timeout=15)
    summary = dict(
        batch_count=24, items=len(predictions), model_calls=n,
        input_tokens=tokens, output_tokens=n, cache_hits=192 - n,
        wrong_ids_baseline=sum(r['wrong_id'] for r in rows if not r['fixed']),
        wrong_ids_fixed=sum(r['wrong_id'] for r in rows if r['fixed']),
        wrong_total_baseline=sum(r['wrong_total'] for r in rows if not r['fixed']),
        wrong_total_fixed=sum(r['wrong_total'] for r in rows if r['fixed']),
        paid_calls=0, transport='sentry-real',
    )
    for k, v in [('summary', summary), ('predictions', predictions), ('rows', rows)]:
        (out / (k + '.json')).write_text(json.dumps(v, indent=2))
    print(json.dumps(summary))

if __name__ == '__main__':
    main(sys.argv[1])
