"""Single-GPU LoRA + GRPO training and deterministic inference."""
import argparse, csv, json, re, time
from pathlib import Path
from reward import messages, parse_answer, INVALID

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000

def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime.')
    # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to('cuda')
    return model, tok, bf16

def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    import re
    from reward import REWARDS, TWO_DIGIT
    set_seed(a.seed)
    model,tok,bf16=load_base()
    if a.init_adapter:  # continue from an SFT warm-start adapter
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,str(a.init_adapter),is_trainable=True)
    else: model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=a.alpha or 2*a.rank,target_modules=a.targets.split(','),lora_dropout=0.0,bias='none'))
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0<n<=CAP
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    if a.curriculum: rows.sort(key=lambda r:['easy','medium','hard'].index(r['difficulty']))  # easy -> hard, no shuffle
    assert (2*a.accum)%a.num_gen==0, '2*accum must be divisible by num_gen'
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'config.json').write_text(json.dumps({k:str(v) for k,v in vars(a).items()},indent=2))
    extra=[r for r in rows if r['id'] in set(a.repeat_ids.read_text().split())]*(a.repeat_ids_n-1) if a.repeat_ids else []  # e.g. boundary_ids.txt from sft
    if a.repeat_hard>1: rows+=[r for r in rows if re.fullmatch(TWO_DIGIT,r['expression'])]*(a.repeat_hard-1)  # reweight toward A * BC - D
    rows+=extra
    ds=Dataset.from_list([{'prompt':messages(r['expression'],a.prompt),'answer':int(r['answer']),'expression':r['expression']} for r in rows])
    # num_gen completions per prompt; 2 completions per forward/backward microbatch; 2*accum completions per optimizer step.
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps,per_device_train_batch_size=2,gradient_accumulation_steps=a.accum,num_generations=a.num_gen,max_prompt_length=384,max_completion_length=a.max_completion,learning_rate=a.lr,temperature=a.temperature,top_p=1.0,top_k=None,beta=a.beta,loss_type='grpo',num_iterations=1,fp16=not bf16,bf16=bf16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,save_strategy='no',report_to='none',remove_unused_columns=False,shuffle_dataset=not a.curriculum,seed=a.seed)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs=REWARDS[a.reward],train_dataset=ds)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2))
    stats={'trainable_parameters':n,'seconds':time.monotonic()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'gpu':torch.cuda.get_device_name(),'steps':a.steps,'seed':a.seed}
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats)

def predict(a):
    import torch
    from peft import PeftModel
    model,tok,_=load_base()
    if a.adapter: model=PeftModel.from_pretrained(model,str(a.adapter))
    model.eval(); model.config.use_cache=True
    cfg=a.adapter and a.adapter.parent/'config.json'
    prompt=a.prompt or (json.loads(cfg.read_text()).get('prompt','basic') if cfg and cfg.exists() else 'basic')  # same prompt as training
    print(f'Prompt: {prompt}')
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    if a.limit: rows=rows[:a.limit]
    rp={} if a.rep_penalty is None else {'repetition_penalty':a.rep_penalty}
    preds=[]; traces=[]
    for i in range(0,len(rows),a.batch):
        batch=rows[i:i+a.batch]
        prompts=[tok.apply_chat_template(messages(r['expression'],prompt),tokenize=False,add_generation_prompt=True) for r in batch]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids=model.generate(**inputs,**rp,max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=tok.pad_token_id,use_cache=True)
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for r,t in zip(batch,texts):
            pred=parse_answer(t); preds.append({'id':r['id'],'answer':pred}); traces.append({'id':r['id'],'completion':t,'prediction':pred})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    if rows and 'answer' in rows[0]:
        for level in ('all','easy','medium','hard'):
            pairs=[(r,p) for r,p in zip(rows,preds) if level=='all' or r['difficulty']==level]
            if pairs: print(f'{level}: {sum(int(r["answer"])==p["answer"] for r,p in pairs)/len(pairs):.2%} (n={len(pairs)})')
    print(f'Saved {len(preds)} predictions to {a.output}')

def sample(a):
    """Sample k completions per training question and mark those whose final answer equals the provided label."""
    import re, torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(a.seed); model,tok,_=load_base()
    if a.adapter: model=PeftModel.from_pretrained(model,str(a.adapter))
    model.eval(); model.config.use_cache=True
    with open(a.data,newline='') as f: rows=[r for r in csv.DictReader(f) if re.fullmatch(a.match,r['expression'])]
    out=[]
    for i in range(0,len(rows),a.batch):
        batch=rows[i:i+a.batch]
        prompts=[tok.apply_chat_template(messages(r['expression'],a.prompt),tokenize=False,add_generation_prompt=True) for r in batch]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids=model.generate(**inputs,max_new_tokens=128,do_sample=True,temperature=a.temperature,top_p=1.0,top_k=None,repetition_penalty=1.0,num_return_sequences=a.k,pad_token_id=tok.pad_token_id,use_cache=True)
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for j,t in enumerate(texts):
            r=batch[j//a.k]; out.append({'id':r['id'],'expression':r['expression'],'answer':int(r['answer']),'completion':t,'correct':parse_answer(t)==int(r['answer'])})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(''.join(json.dumps(o)+'\n' for o in out))
    print(f'{sum(o["correct"] for o in out)}/{len(out)} samples correct; {len({o["id"] for o in out if o["correct"]})}/{len(rows)} questions with a correct sample')

def gen(model,tok,exprs,prompt,batch=32,temperature=0):
    """Completions for a list of expressions: greedy (same settings as predict), or sampled when temperature > 0."""
    import torch
    out=[]
    for i in range(0,len(exprs),batch):
        prompts=[tok.apply_chat_template(messages(e,prompt),tokenize=False,add_generation_prompt=True) for e in exprs[i:i+batch]]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            kw=dict(do_sample=True,temperature=temperature,top_p=1.0,top_k=None,repetition_penalty=1.0) if temperature>0 else dict(do_sample=False)
            ids=model.generate(**inputs,max_new_tokens=128,pad_token_id=tok.pad_token_id,use_cache=True,**kw)
        out+=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
    return out

def rev_digits(completion):
    # Addition and subtraction lines rewritten so the result's digits come right to left first: "918 - 15: 3 0 9 -> 903".
    # Right to left, each digit needs only the digits above it and the carry or borrow, so nothing has to be decided ahead.
    return re.sub(r'^(\d+ [-+] \d+) = (\d+)$',lambda m:f"{m[1]}: {' '.join(m[2][::-1])} -> {m[2]}",completion,flags=re.M)
assert rev_digits('680 + 238 = 918\n918 - 15 = 903\n3 * 4 = 12\nFINAL: 903')=='680 + 238: 8 1 9 -> 918\n918 - 15: 3 0 9 -> 903\n3 * 4 = 12\nFINAL: 903'

def near_boundary(completion):
    """True when the last subtraction P - D of a trace has tens digits equal or one apart, so the ones column decides
    whether the hundreds digit changes (the step the model slips on most). Used only to choose which of the provided
    training questions to repeat; it reads the numbers the model wrote in its own verified trace."""
    import re
    m=re.findall(r'(\d+) - (\d+) = \d+',completion)
    return bool(m) and -10<=int(m[-1][0])%100-int(m[-1][1])<=9

def decompose(a):
    """Build SFT data from the model's own outputs. For A * BC - D the model is asked each sub-step as its own
    question (A * B0, A * C, their sum, minus D) and its answers are chained into a four-line trace; the trace is
    kept only if its final number equals the provided training label. Other questions keep the model's own
    correct completion. Every number comes from the model; no arithmetic is computed in code."""
    import re
    from peft import PeftModel
    from reward import TWO_DIGIT
    model,tok,_=load_base()
    if a.adapter: model=PeftModel.from_pretrained(model,str(a.adapter))
    model.eval(); model.config.use_cache=True
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    pat=r'(\d+) \* (\d)(\d) - (\d+)' if (a.sub_split or a.cover_zero or a.chunk or a.order2 or a.vote or a.comp or a.low or a.routes) else TWO_DIGIT
    hard=[(r,re.fullmatch(pat,r['expression']).groups()) for r in rows if re.fullmatch(pat,r['expression'])]
    if a.routes:
        # Single-step practice from the provided hard questions. Each A * BC - D is worked along several routes (as
        # written and with the factors swapped; adding then subtracting, subtracting then adding, rounding the tens up,
        # taking the tens of D first). Every number is a model answer and a route counts only if it ends on the
        # training label. The additions and subtractions with a four-digit number on such routes are written out as
        # one-line items in the usual format, for `sft --extra`.
        def ask(exprs):
            keys=list(exprs); res=[parse_answer(t) for t in gen(model,tok,[exprs[k] for k in keys],a.prompt)]
            return {k:v for k,v in zip(keys,res) if v!=INVALID and v>=0}
        Q={}  # (row index, 0 as written / 1 factors swapped) -> first factor, tens digit, ones digit, D, label
        for i,(r,(A,B,C,D)) in enumerate(hard):
            Q[i,0]=(A,B,C,int(D),int(r['answer']))
            if len(A)==2: Q[i,1]=(B+C,A[0],A[1],int(D),int(r['answer']))
        routes=[]  # (key, [(step, model answer), (step, model answer)])
        def chain(keys,first,second):
            r1=ask({k:first(k) for k in keys}); r2=ask({k:second(k,r1[k]) for k in r1})
            routes.extend((k,[(first(k),r1[k]),(second(k,r1[k]),r2[k])]) for k in r2); return r1
        x=ask({k:f'{v[0]} * {v[1]}0' for k,v in Q.items()}); y=ask({k:f'{Q[k][0]} * {Q[k][2]}' for k in x if Q[k][2]!='0'})
        P=chain(list(y),lambda k:f'{x[k]} + {y[k]}',lambda k,p:f'{p} - {Q[k][3]}')
        chain([k for k in y if x[k]>=Q[k][3]],lambda k:f'{x[k]} - {Q[k][3]}',lambda k,m:f'{m} + {y[k]}')
        X=ask({k:f'{Q[k][0]} * '+(f'{int(Q[k][1])+1}0' if Q[k][1]!='9' else '100') for k in y}); w=ask({k:f'{Q[k][0]} * {10-int(Q[k][2])}' for k in X})
        chain(list(w),lambda k:f'{X[k]} - {w[k]}',lambda k,p:f'{p} - {Q[k][3]}')
        chain([k for k in w if X[k]>=Q[k][3]],lambda k:f'{X[k]} - {Q[k][3]}',lambda k,v:f'{v} - {w[k]}')
        chain([k for k in P if k[1]==0 and Q[k][3]>=10 and Q[k][3]%10],lambda k:f'{P[k]} - {Q[k][3]//10}0',lambda k,m:f'{m} - {Q[k][3]%10}')
        items={}
        for k,steps in routes:
            if steps[-1][1]!=Q[k][4]: continue
            for step,val in steps:
                if max(len(n) for n in re.findall(r'\d+',step))>=4 or val>=1000: items.setdefault(step,(hard[k[0]][0]['id'],val))
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(''.join(json.dumps({'id':f'{q}_step{j}','expression':s,'kind':'step','completion':f'{s} = {v}\nFINAL: {v}'})+'\n' for j,(s,(q,v)) in enumerate(items.items())))
        print(f'routes ending on the label: {sum(s[-1][1]==Q[k][4] for k,s in routes)}/{len(routes)}; four-digit steps kept: {len(items)}'); return
    def build(todo,temperature):  # one pass over the questions in todo; returns {row index: verified trace}
        ask=lambda exprs:[parse_answer(t) for t in gen(model,tok,exprs,a.prompt,temperature=temperature)]
        lines={i:[] for i in todo}; alive=set(todo)
        def stage(exprs):  # {row index: sub-question}; appends "question = model answer" and returns the answers
            idx=[i for i in exprs if i in alive]; res=ask([exprs[i] for i in idx]); got={}
            for i,v in zip(idx,res):
                if v==INVALID: alive.discard(i)
                else: lines[i].append(f'{exprs[i]} = {v}'); got[i]=v
            return got
        two=[i for i in todo if hard[i][1][2]!='0']
        r1=stage({i:f'{hard[i][1][0]} * {hard[i][1][1]}0' for i in todo})  # A * B0 (the whole product when C is 0)
        if a.order2:  # practice ordering: A * B0, minus D, then plus A * C (still checked against the training label)
            y=stage({i:f'{r1[i]} - {hard[i][1][3]}' for i in todo if i in r1})
            z=stage({i:f'{hard[i][1][0]} * {hard[i][1][2]}' for i in two if y.get(i,-1)>=0})
            fin={i:v for i,v in y.items() if i not in two}; fin.update(stage({i:f'{y[i]} + {z[i]}' for i in z}))
            return {i:'\n'.join(lines[i])+f'\nFINAL: {fin[i]}' for i in fin if i in alive and fin[i]==int(hard[i][0]['answer'])}
        r2=stage({i:f'{hard[i][1][0]} * {hard[i][1][2]}' for i in two})
        cur=dict(r1); alive.difference_update(i for i in two if i not in r2)
        cur.update(stage({i:f'{r1[i]} + {r2[i]}' for i in two if i in r1 and i in r2}))
        sub2=[i for i in todo if a.sub_split and len(hard[i][1][3])==2 and hard[i][1][3][1]!='0']
        mid=stage({i:f'{cur[i]} - {hard[i][1][3][0]}0' for i in sub2 if i in alive})
        fin=stage({i:(f'{mid[i]} - {hard[i][1][3][1]}' if i in sub2 else f'{cur[i]} - {hard[i][1][3]}') for i in todo if i in alive and (i in mid or i not in sub2)})
        return {i:'\n'.join(lines[i])+f'\nFINAL: {fin[i]}' for i in todo if i in alive and fin.get(i)==int(hard[i][0]['answer'])}
    def build_chunk(todo,temperature):
        # Same idea, but sums and differences are done on the last two digits first, then the leading digits with
        # the carry or borrow. Code only slices digit strings and compares; every result is a model answer.
        def ask(exprs):  # {key: sub-question} -> {key: model answer}, invalid answers dropped
            keys=list(exprs); res=[parse_answer(t) for t in gen(model,tok,[exprs[k] for k in keys],a.prompt,temperature=temperature)]
            return {k:v for k,v in zip(keys,res) if v!=INVALID and v>=0}
        lo=lambda x:str(int(str(x)[-2:])); hi=lambda x:str(x)[:-2] or '0'
        lines={i:[] for i in todo}; R={}
        two=[i for i in todo if hard[i][1][2]!='0']
        P=ask({i:f'{hard[i][1][0]} * {hard[i][1][1]}0' for i in todo})
        for i in P: lines[i].append(f'{hard[i][1][0]} * {hard[i][1][1]}0 = {P[i]}')
        Q=ask({i:f'{hard[i][1][0]} * {hard[i][1][2]}' for i in two if i in P})
        for i in Q: lines[i].append(f'{hard[i][1][0]} * {hard[i][1][2]} = {Q[i]}')
        for i in P:
            if i not in two: R[i]=str(P[i])
        S=ask({i:f'{lo(P[i])} + {lo(Q[i])}' for i in Q}); S={i:v for i,v in S.items() if v<=198}
        terms={i:[hi(P[i])]+([hi(Q[i])] if hi(Q[i])!='0' else [])+(['1'] if len(str(S[i]))==3 else []) for i in S}
        t1=ask({i:f'{terms[i][0]} + {terms[i][1]}' for i in S if len(terms[i])>=2})
        t2=ask({i:f'{t1[i]} + 1' for i in t1 if len(terms[i])==3})
        for i in S:
            lines[i].append(f'{lo(P[i])} + {lo(Q[i])} = {S[i]}')
            if len(terms[i])==1: h=terms[i][0]
            else:
                h=(t2 if len(terms[i])==3 else t1).get(i)
                if h is None: continue
                lines[i].append(' + '.join(terms[i])+f' = {h}')
            R[i]=f'{h}{str(S[i])[-2:].zfill(2)}'; lines[i].append(f'{P[i]} + {Q[i]} = {R[i]}')
        D={i:hard[i][1][3] for i in R}
        borrow={i for i in R if int(lo(R[i]))<int(D[i])}
        d=ask({i:(f'1{lo(R[i]).zfill(2)} - {D[i]}' if i in borrow else f'{lo(R[i])} - {D[i]}') for i in R}); d={i:v for i,v in d.items() if v<=99}
        h2=ask({i:f'{hi(R[i])} - 1' for i in borrow if i in d and hi(R[i])!='0'})
        out={}
        for i in d:
            if i in borrow:
                if i not in h2: continue
                lines[i]+=[f'1{lo(R[i]).zfill(2)} - {D[i]} = {d[i]}',f'{hi(R[i])} - 1 = {h2[i]}']; head=str(h2[i])
            else:
                lines[i].append(f'{lo(R[i])} - {D[i]} = {d[i]}'); head=hi(R[i])
            fin=str(int(head+str(d[i]).zfill(2))); lines[i].append(f'{R[i]} - {D[i]} = {fin}')
            if int(fin)==int(hard[i][0]['answer']): out[i]='\n'.join(lines[i])+f'\nFINAL: {fin}'
        return out
    tally={}; mixed={}
    def build_vote(todo,temperature):
        # Three routes to the same answer, sharing the two products: (1) add the parts, then subtract D; (2) subtract D
        # from the tens part, then add the ones part; (3) combine the ones part with D first. Each route is one line.
        # A trace is kept when all three routes reach the training label (A * B0 - D has one route: two lines).
        # Traces where exactly one route misses are collected too (mixed): they show that the routes are worked
        # independently and that FINAL is the value two routes agree on; the missed line is not learned (see sft).
        def ask(exprs):
            keys=list(exprs); res=[parse_answer(t) for t in gen(model,tok,[exprs[k] for k in keys],a.prompt,temperature=temperature)]
            return {k:v for k,v in zip(keys,res) if v!=INVALID and v>=0}
        A,B,C,D=[lambda i,k=k:hard[i][1][k] for k in range(4)]
        two=[i for i in todo if C(i)!='0']
        x=ask({i:f'{A(i)} * {B(i)}0' for i in two}); y=ask({i:f'{A(i)} * {C(i)}' for i in x})
        P=ask({i:f'{x[i]} + {y[i]}' for i in y}); L1=ask({i:f'{P[i]} - {D(i)}' for i in P})
        q=ask({i:f'{x[i]} - {D(i)}' for i in y}); L2=ask({i:f'{q[i]} + {y[i]}' for i in q})
        up={i for i in y if y[i]>=int(D(i))}  # which way round the ones part and D are combined
        r=ask({i:(f'{y[i]} - {D(i)}' if i in up else f'{D(i)} - {y[i]}') for i in y})
        L3=ask({i:(f'{x[i]} + {r[i]}' if i in up else f'{x[i]} - {r[i]}') for i in r})
        out={}
        z=ask({i:f'{A(i)} * {B(i)}0' for i in todo if i not in two}); zl=ask({i:f'{z[i]} - {D(i)}' for i in z})
        for i in zl:
            if zl[i]==int(hard[i][0]['answer']): out[i]=f'{A(i)} * {B(i)}0 = {z[i]}\n{z[i]} - {D(i)} = {zl[i]}\nFINAL: {zl[i]}'
        for i in two:
            label=int(hard[i][0]['answer']); hits=[L.get(i)==label for L in (L1,L2,L3)]
            if temperature==0: tally[i]=hits
            if i in L1 and i in L2 and i in L3 and sum(hits)>=2:
                third=f'{y[i]} - {D(i)} = {r[i]} + {x[i]} = {L3[i]}' if i in up else f'{D(i)} - {y[i]} = {r[i]}, {x[i]} - {r[i]} = {L3[i]}'
                t='\n'.join([f'{A(i)} * {B(i)}0 = {x[i]}',f'{A(i)} * {C(i)} = {y[i]}',f'{x[i]} + {y[i]} = {P[i]} - {D(i)} = {L1[i]}',f'{x[i]} - {D(i)} = {q[i]} + {y[i]} = {L2[i]}',third])+f'\nFINAL: {label}'
                if all(hits): out[i]=t
                elif len(mixed.setdefault(i,{}))<a.vote_mixed: mixed[i][t]=2+hits.index(False)  # line number of the route that missed
        return out
    def build_comp(todo,temperature):
        # The final subtraction P - D is done with a complement: 100 - D, P - 100, then the last two digits of P plus
        # the complement (a two-digit sum, the kind the easy questions train), added to the hundreds. Code only slices
        # digit strings; every result is a model answer, and a trace is kept only if it ends on the training label.
        def ask(exprs):
            keys=list(exprs); res=[parse_answer(t) for t in gen(model,tok,[exprs[k] for k in keys],a.prompt,temperature=temperature)]
            return {k:v for k,v in zip(keys,res) if v!=INVALID and v>=0}
        A,B,C,D=[lambda i,k=k:hard[i][1][k] for k in range(4)]
        two=[i for i in todo if C(i)!='0']; lines={i:[] for i in todo}
        x=ask({i:f'{A(i)} * {B(i)}0' for i in todo}); y=ask({i:f'{A(i)} * {C(i)}' for i in two if i in x})
        s1=ask({i:f'{x[i]} + {y[i]}' for i in y}); P={i:(s1[i] if i in two else x[i]) for i in x if i in s1 or i not in two}
        for i in P:
            lines[i].append(f'{A(i)} * {B(i)}0 = {x[i]}')
            if i in two: lines[i]+=[f'{A(i)} * {C(i)} = {y[i]}',f'{x[i]} + {y[i]} = {P[i]}']
        P={i:v for i,v in P.items() if v>=100}
        c=ask({i:f'100 - {D(i)}' for i in P}); Q=ask({i:f'{P[i]} - 100' for i in c})
        lo={i:str(int(str(P[i])[-2:])) for i in Q}; s=ask({i:f'{lo[i]} + {c[i]}' for i in Q})
        hund={i:(str(Q[i])[:-2]+'00' if len(str(Q[i]))>2 else '0') for i in s}
        L=ask({i:f'{hund[i]} + {s[i]}' for i in s})
        return {i:'\n'.join(lines[i]+[f'100 - {D(i)} = {c[i]}',f'{P[i]} - 100 = {Q[i]}',f'{lo[i]} + {c[i]} = {s[i]}',f'{hund[i]} + {s[i]} = {L[i]}'])+f'\nFINAL: {L[i]}' for i in L if L[i]==int(hard[i][0]['answer'])}
    if a.chunk: build=build_chunk
    plain=build
    def build_low(todo,temperature):
        # No step has a four-digit number: A * B (tens digit, without its zero), A * C, A * C - D, then A * B plus that
        # result without its last digit; the answer is this sum followed by that last digit. Code only cuts and joins
        # digit strings; every result is a model answer, and a trace is kept only if it ends on the training label.
        # Questions where C is 0 or A * C is smaller than D keep the usual four-line trace.
        def ask(exprs):
            keys=list(exprs); res=[parse_answer(t) for t in gen(model,tok,[exprs[k] for k in keys],a.prompt,temperature=temperature)]
            return {k:v for k,v in zip(keys,res) if v!=INVALID and v>=0}
        A,B,C,D=[lambda i,k=k:hard[i][1][k] for k in range(4)]
        two=[i for i in todo if C(i)!='0']
        q=ask({i:f'{A(i)} * {B(i)}' for i in two}); y=ask({i:f'{A(i)} * {C(i)}' for i in q})
        main=[i for i in y if y[i]>=int(D(i))]
        z=ask({i:f'{y[i]} - {D(i)}' for i in main}); pre={i:str(z[i])[:-1] or '0' for i in z}
        s=ask({i:f'{q[i]} + {pre[i]}' for i in z})
        out={i:f'{A(i)} * {B(i)} = {q[i]}\n{A(i)} * {C(i)} = {y[i]}\n{y[i]} - {D(i)} = {z[i]}\n{q[i]} + {pre[i]} = {s[i]}\nFINAL: {s[i]}{str(z[i])[-1]}' for i in s if f'{s[i]}{str(z[i])[-1]}'==hard[i][0]['answer'].strip()}
        out.update(plain([i for i in todo if i not in two or (i in y and y[i]<int(D(i)))],temperature))
        return out
    if a.comp: build=build_comp
    if a.low: build=build_low
    if a.vote: build=build_vote
    done=build(list(range(len(hard))),0); first=set(done)
    for _ in range(a.retries):  # sampled retries for the questions whose greedy trace missed the label
        todo=[i for i in range(len(hard)) if i not in done]
        if not todo: break
        done.update(build(todo,a.temperature))
    for _ in range(a.vote_passes if a.vote else 0): build(list(range(len(hard))),a.temperature)  # sampled passes that only collect mixed traces
    out=[{'id':hard[i][0]['id'],'expression':hard[i][0]['expression'],'kind':'order2' if a.order2 else 'vote' if a.vote else 'split','recovered':i not in first,'completion':done[i],**({'prompt':'order2'} if a.order2 else {})} for i in sorted(done)]
    out+=[{'id':hard[i][0]['id'],'expression':hard[i][0]['expression'],'kind':'vote','recovered':False,'completion':t,'wrong':w} for i in sorted(mixed) for t,w in mixed[i].items()]
    print(f'greedy traces: {len(first)}/{len(hard)}; recovered by sampling: {len(done)-len(first)}'+(f'; mixed traces (one route misses): {sum(len(m) for m in mixed.values())}' if a.vote else ''))
    if tally: print('routes right at greedy (1, 2, 3):',[sum(h[k] for h in tally.values()) for k in range(3)],'of',len(tally),'| at least two right:',sum(sum(h)>=2 for h in tally.values()),'| all three:',sum(all(h) for h in tally.values()),'| none:',sum(not any(h) for h in tally.values()))
    if tok is not None and out: print('longest trace in tokens:',max(len(tok(o['completion'],add_special_tokens=False)['input_ids']) for o in out))
    n_split=len(out)
    others=[] if a.order2 else [r for r in rows if not re.fullmatch(pat,r['expression'])]
    for r,t in zip(others,gen(model,tok,[r['expression'] for r in others],a.prompt)):
        if parse_answer(t)==int(r['answer']): out.append({'id':r['id'],'expression':r['expression'],'kind':'own','completion':t.strip()})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(''.join(json.dumps(o)+'\n' for o in out))
    print(f'split traces kept: {n_split}/{len(hard)}; own correct completions kept: {len(out)-n_split}/{len(others)}')

def sft(a):
    """Supervised LoRA warm start on the traces from `decompose` (loss on the completion tokens only)."""
    import random, torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    set_seed(a.seed); model,tok,bf16=load_base()
    up=a.rank_up.split(',') if a.rank_up else []  # these modules get rank+1 (same alpha/rank), to use the rest of the parameter budget
    model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=a.alpha or 2*a.rank,target_modules=a.targets.split(','),lora_dropout=0.0,bias='none',rank_pattern={m:a.rank+1 for m in up},alpha_pattern={m:(a.alpha or 2*a.rank)*(a.rank+1)/a.rank for m in up}))
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0<n<=CAP
    data=[json.loads(l) for l in a.data.read_text().splitlines()]
    near=[d for d in data if d['kind']=='split' and near_boundary(d['completion'])]
    data+=[d for d in data if d['kind'] in ('split','vote')]*(a.repeat_split-1)
    data+=near*(a.repeat_boundary-1)
    if a.rev:
        for d in {id(d):d for d in data}.values(): d['completion']=rev_digits(d['completion'])  # train on these with --prompt rev
    data+=[d for d in data if d.get('recovered')]*(a.repeat_recovered-1)
    if a.extra: data+=[json.loads(l) for l in a.extra.read_text().splitlines()]*a.repeat_extra  # practice traces (own prompt)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'config.json').write_text(json.dumps({k:str(v) for k,v in vars(a).items()},indent=2))
    (a.output/'boundary_ids.txt').write_text('\n'.join(d['id'] for d in near)+'\n'); print(f'near-boundary traces: {len(near)}')
    tok.padding_side='right'
    def encode(batch):
        P=[tok.apply_chat_template(messages(d['expression'],d.get('prompt',a.prompt)),tokenize=False,add_generation_prompt=True) for d in batch]
        x=tok([p+d['completion']+'<|im_end|>' for p,d in zip(P,batch)],padding=True,add_special_tokens=False,return_tensors='pt',return_offsets_mapping=True); off=x.pop('offset_mapping'); x=x.to('cuda')
        labels=x['input_ids'].clone(); labels[x['attention_mask']==0]=-100
        for i,(p,d) in enumerate(zip(P,batch)):
            labels[i,:len(tok(p,add_special_tokens=False)['input_ids'])]=-100
            if 'wrong' in d:  # a route line that missed the label stays as context but is not a training target
                ls=d['completion'].split('\n'); s=len(p)+sum(len(l)+1 for l in ls[:d['wrong']]); e=s+len(ls[d['wrong']])
                labels[i,((off[i,:,0]<e)&(off[i,:,1]>s)).to(labels.device)]=-100
        return x,labels
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr)
    rng=random.Random(a.seed); model.train(); step=0; start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs):
        rng.shuffle(data)
        for i in range(0,len(data),a.batch):
            x,labels=encode(data[i:i+a.batch])
            with torch.autocast('cuda',dtype=torch.bfloat16 if bf16 else torch.float16):
                loss=model(**x,labels=labels).loss
            loss.backward(); opt.step(); opt.zero_grad(); step+=1
            if step%20==0: print(f'epoch {ep} step {step} loss {loss.item():.4f}',flush=True)
    tok.padding_side='left'
    model.save_pretrained(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    stats={'trainable_parameters':n,'seconds':time.monotonic()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'gpu':torch.cuda.get_device_name(),'examples':len(data),'epochs':a.epochs,'seed':a.seed}
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats)

def average(a):
    """Average the LoRA weights of adapters that were fine-tuned from the same starting adapter. The result is one
    adapter of the same size, used like any other (single greedy completion at inference)."""
    import shutil
    from safetensors.torch import load_file, save_file
    sd=[load_file(str(r/'adapter'/'adapter_model.safetensors')) for r in a.runs]
    assert all(s.keys()==sd[0].keys() for s in sd)
    avg={k:(sum(s[k].float() for s in sd)/len(sd)).to(sd[0][k].dtype) for k in sd[0]}
    n=sum(v.numel() for v in avg.values()); assert 0<n<=CAP
    shutil.copytree(a.runs[0]/'adapter',a.output/'adapter',dirs_exist_ok=True)
    save_file(avg,str(a.output/'adapter'/'adapter_model.safetensors'))
    cfg=json.loads((a.runs[0]/'config.json').read_text()); cfg['averaged_from']=[str(r) for r in a.runs]
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print(f'averaged {len(sd)} adapters ({n:,} parameters) -> {a.output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',type=Path,default=Path('data/train.csv')); t.add_argument('--output',type=Path,default=Path('run')); t.add_argument('--steps',type=int,default=150); t.add_argument('--rank',type=int,default=8); t.add_argument('--lr',type=float,default=2e-5); t.add_argument('--seed',type=int,default=42)
    t.add_argument('--alpha',type=float,default=0,help='LoRA alpha (0 = 2*rank)'); t.add_argument('--targets',default='q_proj,v_proj')
    t.add_argument('--num-gen',type=int,default=4); t.add_argument('--accum',type=int,default=4); t.add_argument('--temperature',type=float,default=0.9)
    t.add_argument('--beta',type=float,default=0.02); t.add_argument('--max-completion',type=int,default=64)
    t.add_argument('--reward',choices=['basic','shaped','format','split','chunk'],default='basic'); t.add_argument('--curriculum',action='store_true'); t.add_argument('--init-adapter',type=Path,help='start GRPO from this adapter (SFT warm start)'); t.add_argument('--repeat-ids',type=Path,help='file of training ids to repeat (boundary_ids.txt written by sft)'); t.add_argument('--repeat-ids-n',type=int,default=1); t.add_argument('--repeat-hard',type=int,default=1,help='times each A * BC - D question appears'); t.add_argument('--prompt',choices=['basic','steps','split','split2','chunk','borrow','order2','vote','comp','rev','low'],default='basic')
    e=sub.add_parser('predict'); e.add_argument('--data',type=Path,default=Path('data/validation.csv')); e.add_argument('--adapter',type=Path); e.add_argument('--output',type=Path,default=Path('predictions.csv')); e.add_argument('--batch',type=int,default=8); e.add_argument('--limit',type=int,default=0)
    e.add_argument('--max-new-tokens',type=int,default=64,choices=range(1,129),metavar='1..128'); e.add_argument('--prompt',choices=['basic','steps','split','split2','chunk','borrow','order2','vote','comp','rev','low'],help='default: from the adapter run config')
    e.add_argument('--rep-penalty',type=float,default=None,help='default: model generation_config value; training samples with 1.0')
    s=sub.add_parser('sample'); s.add_argument('--data',type=Path,default=Path('data/train.csv')); s.add_argument('--adapter',type=Path); s.add_argument('--output',type=Path,required=True)
    s.add_argument('--prompt',choices=['basic','steps','split','split2','chunk','borrow','order2','vote','comp','rev','low'],default='split'); s.add_argument('--match',default='.*',help='regex on the expression'); s.add_argument('--k',type=int,default=8)
    s.add_argument('--temperature',type=float,default=1.0); s.add_argument('--batch',type=int,default=16); s.add_argument('--seed',type=int,default=42)
    d=sub.add_parser('decompose'); d.add_argument('--data',type=Path,default=Path('data/train.csv')); d.add_argument('--adapter',type=Path); d.add_argument('--output',type=Path,required=True); d.add_argument('--prompt',choices=['basic','steps','split','split2','chunk','borrow','order2','vote','comp','rev','low'],default='split'); d.add_argument('--sub-split',action='store_true',help='also split the final subtraction into tens then ones, and cover A * B0 - D')
    d.add_argument('--cover-zero',action='store_true',help='also write traces for A * B0 - D'); d.add_argument('--chunk',action='store_true',help='write the sum and the difference in two-digit chunks (train on these with --prompt chunk)'); d.add_argument('--routes',action='store_true',help='write one-line practice items: the four-digit steps of several label-checked routes through each hard question (for sft --extra)'); d.add_argument('--low',action='store_true',help='traces with no four-digit step (train on these with --prompt low)'); d.add_argument('--comp',action='store_true',help='complement traces for the final subtraction (train on these with --prompt comp)'); d.add_argument('--vote',action='store_true',help='three-route traces for A * BC - D (train on these with --prompt vote)'); d.add_argument('--vote-mixed',type=int,default=1,help='mixed traces kept per question'); d.add_argument('--vote-passes',type=int,default=6,help='extra sampled passes that collect mixed traces'); d.add_argument('--order2',action='store_true',help='practice traces in a second order (A * B0, minus D, plus A * C) for the order2 prompt; use with sft --extra'); d.add_argument('--retries',type=int,default=0,help='sampled retries for questions whose greedy trace misses the label'); d.add_argument('--temperature',type=float,default=0.8)
    f=sub.add_parser('sft'); f.add_argument('--data',type=Path,required=True); f.add_argument('--output',type=Path,required=True); f.add_argument('--prompt',choices=['basic','steps','split','split2','chunk','borrow','order2','vote','comp','rev','low'],default='split')
    f.add_argument('--rank',type=int,default=8); f.add_argument('--alpha',type=float,default=0); f.add_argument('--targets',default='q_proj,v_proj'); f.add_argument('--lr',type=float,default=2e-4)
    f.add_argument('--rank-up',help='comma-separated modules that get rank+1, e.g. k_proj,v_proj'); f.add_argument('--rev',action='store_true',help='rewrite addition and subtraction lines with the result digits right to left (use with --prompt rev)'); f.add_argument('--epochs',type=int,default=3); f.add_argument('--batch',type=int,default=16); f.add_argument('--repeat-split',type=int,default=1); f.add_argument('--repeat-boundary',type=int,default=1,help='extra weight for traces whose last subtraction sits at a hundred boundary'); f.add_argument('--extra',type=Path,help='practice traces from decompose --order2'); f.add_argument('--repeat-extra',type=int,default=1); f.add_argument('--repeat-recovered',type=int,default=1,help='extra weight for traces recovered by sampling'); f.add_argument('--seed',type=int,default=42)
    v=sub.add_parser('average'); v.add_argument('--runs',type=Path,nargs='+',required=True,help='run folders fine-tuned from the same adapter'); v.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); {'train':train,'predict':predict,'sample':sample,'decompose':decompose,'sft':sft,'average':average}[a.mode](a)
