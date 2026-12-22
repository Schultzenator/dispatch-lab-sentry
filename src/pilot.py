"""Synthetic logistics lab. No remote transport or external model."""
import asyncio, json, math, random, time, sys
from collections import Counter
from pathlib import Path
import sentry_sdk as sdk
from sentry_sdk.transport import Transport

class Local(Transport):
    def __init__(self):
        super().__init__(); self.events=[]
    def capture_envelope(self,envelope):
        for item in envelope.items:
            if item.type=='transaction': self.events.append(item.payload.json)

# Tiny multinomial text classifier. Each prediction selects an actual local tool.
corpus={'chill':'cold ice chilled frozen fresh dairy', 'protect':'glass fragile ceramic delicate vase mirror', 'basic':'book paper cloth cotton towel linen'}
training={k:Counter(t.split()) for k,t in corpus.items()}
def infer(text):
    words=text.split()
    def score(k):
        return sum(math.log((training[k][w]+1)/(training[k].total()+18)) for w in words)
    best=max(training,key=score)
    if score(best)==min(map(score,training)): raise ValueError('unknown item')
    return best
def chill(i):return 'COLD/'+i
def protect(i):return 'PAD/'+i
def basic(i):return 'STD/'+i
tools={'chill':chill,'protect':protect,'basic':basic}
def orders(b):
    rng=random.Random(b);out={}
    for j in range(8):
        k=rng.choice(list(corpus)); ident=f'B{b:02d}-{j+1}'
        out[ident]=('parcel '+rng.choice(corpus[k].split()),{'protect':'PAD','chill':'COLD','basic':'STD'}[k]+'/'+ident)
    return out
def join(ids,answers,fixed):
    if len(ids)!=len(set(ids)) or len(ids)!=len(answers) or set(ids)!={k for k,_ in answers}: raise ValueError('incomplete or inconsistent batch')
    if fixed:
        if any(v not in {p+'/'+k for p in ('COLD','PAD','STD')} for k,v in answers):raise ValueError('damaged label')
        return dict(answers)
    return dict(zip(ids,[v for _,v in answers]))

async def run(b,mode,fixed):
    data=orders(b);ids=list(data);order=list(range(8))
    if mode=='swap':order[1],order[5]=order[5],order[1]
    if mode=='shuffle':random.Random(100+b).shuffle(order)
    queue=asyncio.Queue();gates=[asyncio.Event() for _ in ids];answers=[]
    start=time.perf_counter()
    with sdk.start_transaction(name='parcel.batch',op='gen_ai.invoke_agent') as root:
        root.set_data('gen_ai.agent.name','DispatchLab');root.set_data('lab.order',mode);root.set_data('lab.fixed',fixed);root.set_data('lab.batch',b)
        async def worker(j):
            i=ids[j];text=data[i][0]
            with sdk.start_span(op='ml.classify',name='Select packing tool') as span:
                k=infer(text);span.set_data('lab.parcel',i);span.set_data('lab.word_tokens',len(text.split()));span.set_data('lab.model','multinomial-nb-v1')
            with sdk.start_span(op='gen_ai.execute_tool',name=k) as span:
                span.set_data('gen_ai.tool.name',k);span.set_data('lab.parcel',i)
                label=tools[k](i);await gates[j].wait();span.set_data('lab.rank',order.index(j));queue.put_nowait((i,label))
        tasks=[asyncio.create_task(worker(j)) for j in range(8)]
        await asyncio.sleep(0)
        for j in order:
            gates[j].set();answers.append(await asyncio.wait_for(queue.get(),timeout=3))
        await asyncio.gather(*tasks)
        with sdk.start_span(op='batch.join',name='by id' if fixed else 'by position') as span:
            result=join(ids,answers,fixed);wrong=[i for i in ids if result[i]!=data[i][1]]
            span.set_data('lab.wrong',len(wrong));span.set_data('lab.pairs',[i+' -> '+result[i] for i in ids]);span.set_data('lab.count',len(result))
        tid=root.trace_id
    return dict(batch=b,mode=mode,fixed=fixed,trace=tid,ms=round((time.perf_counter()-start)*1000,4),wrong=len(wrong),order=order,labels=[result[i] for i in ids])

async def main():
    target=Path(sys.argv[1]);target.mkdir(exist_ok=False)
    sink=Local();sdk.init(dsn='',transport=sink,stream_gen_ai_spans=False,default_integrations=False,auto_enabling_integrations=False,traces_sample_rate=1.0,send_default_pii=False,server_name='synthetic',release='dispatchlab-1',environment='offline')
    rows=[]
    for b in range(24):
        for mode in ('ordered','swap','shuffle'):
            for fixed in (bool(b%2),not bool(b%2)): rows.append(await run(b,mode,fixed))
    sdk.flush();assert len(sink.events)==len(rows)==144
    index={e['contexts']['trace']['trace_id']:e for e in sink.events};assert len(index)==144
    for r in rows:
        spans=index[r['trace']]['spans'];assert Counter(x['op'] for x in spans)=={'ml.classify':8,'gen_ai.execute_tool':8,'batch.join':1}
        assert next(x for x in spans if x['op']=='batch.join')['data']['lab.wrong']==r['wrong']
        if r['fixed']:assert not r['wrong']
    stats={}
    for fixed in [False,True]:
        group=[r for r in rows if r['fixed']==fixed];t=sorted(r['ms'] for r in group)
        stats['fixed' if fixed else 'baseline']=dict(correct_batches=sum(not r['wrong'] for r in group),wrong_labels=sum(r['wrong'] for r in group),p50_ms=t[35],p95_ms=t[68],word_tokens=sum(s['data']['lab.word_tokens'] for r in group for s in index[r['trace']]['spans'] if s['op']=='ml.classify'),llm_tokens=None,paid_api_calls=0)
    for name,obj in [('runs',rows),('summary',stats),('local-traces',sink.events)]: (target/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    print(stats)
if __name__=='__main__':asyncio.run(main())
