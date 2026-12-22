"""Local single-token constrained generation; no API or cloud transport."""
import json, hashlib, time, sys, random, itertools, math
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
import sentry_sdk as sdk
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from pilot import Local,orders,tools,join,corpus

MODEL='HuggingFaceTB/SmolLM2-135M-Instruct'
FILES={'model_q4.onnx':'933577110303a2964096d19b6f15d3b4639bef7f99481ac0b61d9f3ad72f392a','tokenizer.json':'9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'}
class Router:
    def __init__(self):
        for name,digest in FILES.items():
            if hashlib.sha256((Path('model')/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
        ort.disable_telemetry_events();opts=ort.SessionOptions();opts.intra_op_num_threads=2
        self.net=ort.InferenceSession('model/model_q4.onnx',opts,providers=['CPUExecutionProvider'])
        self.tok=Tokenizer.from_file('model/tokenizer.json');self.cache={};self.tokens=[]
        self.allowed=[self.tok.encode(k,add_special_tokens=False).ids for k in 'ABC'];assert all(len(k)==1 for k in self.allowed)
    def call(self,text,cache=True):
        if cache and text in self.cache:return self.cache[text]
        p='<|im_start|>system\nYou select the shipping service. Answer only A, B or C.<|im_end|>\n<|im_start|>user\nChoose one letter: A = chilled food, B = delicate breakable objects, C = ordinary dry goods.\nMilk: A\nPorcelain: B\nShirt: C\n'+text.removeprefix('parcel ').capitalize()+':<|im_end|>\n<|im_start|>assistant\n'
        ids=self.tok.encode(p,add_special_tokens=False).ids;n=len(ids)
        with sdk.start_span(op='gen_ai.chat',name='chat SmolLM2-135M-Instruct') as s:
            feed=dict(input_ids=np.array([ids],dtype='int64'),attention_mask=np.ones((1,n),'int64'),position_ids=np.arange(n,dtype='int64')[None,:])
            feed.update({v.name:np.empty((1,3,0,64),'float32') for v in self.net.get_inputs()[3:]})
            logits=self.net.run(['logits'],feed)[0][0,-1];token=max((t[0] for t in self.allowed),key=lambda k:float(logits[k]));letter=self.tok.decode([token]);choice=dict(A='chill',B='protect',C='basic')[letter]
            for key,v in {'gen_ai.request.model':MODEL,'gen_ai.usage.input_tokens':n,'gen_ai.usage.output_tokens':1,'gen_ai.operation.name':'chat','lab.choice':letter,'lab.item':text}.items():s.set_data(key,v)
            self.tokens.append(n)
        if cache:self.cache[text]=choice
        return choice

def record(delivered,key,label):
    if key in delivered:
        if delivered[key]!=label:raise ValueError('conflict')
        return False
    delivered[key]=label;return True

def main(out):
    out.mkdir(exist_ok=False);router=Router();sink=Local()
    sdk.init(dsn='',transport=sink,stream_gen_ai_spans=False,default_integrations=False,auto_enabling_integrations=False,traces_sample_rate=1.,send_default_pii=False,server_name='synthetic',release='DispatchLab-2',environment='offline')
    rows=[];predictions=[]
    for b in range(24):
        data=orders(b);ids=list(data);answers=[];start=time.perf_counter()
        with sdk.start_transaction(op='gen_ai.invoke_agent',name='DispatchLab.route') as tx:
            tx.set_data('gen_ai.agent.name','DispatchLab');tx.set_data('lab.batch',b)
            for i,(text,truth) in data.items():
                hit=text in router.cache;k=router.call(text)
                with sdk.start_span(op='gen_ai.execute_tool',name=k) as sp:
                    sp.set_data('gen_ai.tool.name',k);sp.set_data('lab.cache_hit',hit);sp.set_data('lab.parcel',i)
                    v=tools[k](i);answers.append((i,v));predictions.append(dict(id=i,item=text,actual=v,expected=truth,cached=hit))
            for mode in ['ordered','swap','shuffle']:
                seq=list(answers)
                if mode=='swap':seq[1],seq[5]=seq[5],seq[1]
                if mode=='shuffle':random.Random(100+b).shuffle(seq)
                for fixed in [False,True]:
                    with sdk.start_span(op='batch.join',name=mode+('/id' if fixed else '/position')) as sp:
                        result=join(ids,seq,fixed);wrong=sum(result[i].split('/')[1]!=i for i in ids);bad=sum(result[i]!=data[i][1] for i in ids)
                        sp.set_data('lab.wrong_id',wrong);sp.set_data('lab.wrong_total',bad)
                        rows.append(dict(batch=b,mode=mode,fixed=fixed,wrong_id=wrong,wrong_total=bad,trace=tx.trace_id))
        predictions[-1]['batch_ms']=round((time.perf_counter()-start)*1000,3)
    n=len(router.tokens);tokens=sum(router.tokens);assert len(rows)==144
    with sdk.start_transaction(op='gen_ai.invoke_agent',name='DispatchLab.repeat'):
        for t in list(router.cache)[:4]:assert router.call(t,False)==router.cache[t]
    sdk.flush();assert len(sink.events)==25
    spans=[s for e in sink.events for s in e['spans']];calls=[s for s in spans if s['op']=='gen_ai.chat'];assert len(calls)==n+4
    assert sum(s['data']['gen_ai.usage.input_tokens'] for s in calls)==sum(router.tokens)
    times=sorted(p['batch_ms'] for p in predictions if 'batch_ms' in p)
    summary=dict(batch_count=24,items=len(predictions),model_calls=n,repeat_calls=4,cache_hits=192-n,model_errors=sum(p['actual']!=p['expected'] for p in predictions),input_tokens=tokens,output_tokens=n,repeat_input_tokens=sum(router.tokens)-tokens,repeat_output_tokens=4,paid_calls=0,p50_ms=times[11],p95_ms=times[22],spans=len(spans),transactions=len(sink.events))
    for f in [False,True]:
        a=[r for r in rows if r['fixed']==f];summary['fixed' if f else 'baseline']={k:sum(r[k] for r in a) for k in ('wrong_id','wrong_total')};assert not f or not any(r['wrong_id'] for r in a)
    for k,v in [('summary',summary),('predictions',predictions),('rows',rows),('traces',sink.events)]: (out/(k+'.json')).write_text(json.dumps(v,indent=2))
    print(summary)
if __name__=='__main__':main(Path(sys.argv[1]))
