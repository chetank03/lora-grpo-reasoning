"""Single-GPU LoRA + GRPO training and deterministic inference."""
import argparse, csv, json, time
from pathlib import Path
from reward import messages, parse_answer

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
    model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=a.alpha or 2*a.rank,target_modules=a.targets.split(','),lora_dropout=0.0,bias='none'))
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
    if a.repeat_hard>1: rows+=[r for r in rows if re.fullmatch(TWO_DIGIT,r['expression'])]*(a.repeat_hard-1)  # reweight toward A * BC - D
    ds=Dataset.from_list([{'prompt':messages(r['expression'],a.prompt),'answer':int(r['answer']),'expression':r['expression']} for r in rows])
    # num_gen completions per prompt; 2 completions per forward/backward microbatch; 2*accum completions per optimizer step.
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps,per_device_train_batch_size=2,gradient_accumulation_steps=a.accum,num_generations=a.num_gen,max_prompt_length=256,max_completion_length=a.max_completion,learning_rate=a.lr,temperature=a.temperature,top_p=1.0,top_k=None,beta=a.beta,loss_type='grpo',num_iterations=1,fp16=not bf16,bf16=bf16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,save_strategy='no',report_to='none',remove_unused_columns=False,shuffle_dataset=not a.curriculum,seed=a.seed)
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

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',type=Path,default=Path('train.csv')); t.add_argument('--output',type=Path,default=Path('run')); t.add_argument('--steps',type=int,default=150); t.add_argument('--rank',type=int,default=8); t.add_argument('--lr',type=float,default=2e-5); t.add_argument('--seed',type=int,default=42)
    t.add_argument('--alpha',type=float,default=0,help='LoRA alpha (0 = 2*rank)'); t.add_argument('--targets',default='q_proj,v_proj')
    t.add_argument('--num-gen',type=int,default=4); t.add_argument('--accum',type=int,default=4); t.add_argument('--temperature',type=float,default=0.9)
    t.add_argument('--beta',type=float,default=0.02); t.add_argument('--max-completion',type=int,default=64)
    t.add_argument('--reward',choices=['basic','shaped','format','split'],default='basic'); t.add_argument('--curriculum',action='store_true'); t.add_argument('--repeat-hard',type=int,default=1,help='times each A * BC - D question appears'); t.add_argument('--prompt',choices=['basic','steps','split'],default='basic')
    e=sub.add_parser('predict'); e.add_argument('--data',type=Path,default=Path('validation.csv')); e.add_argument('--adapter',type=Path); e.add_argument('--output',type=Path,default=Path('predictions.csv')); e.add_argument('--batch',type=int,default=8); e.add_argument('--limit',type=int,default=0)
    e.add_argument('--max-new-tokens',type=int,default=64,choices=range(1,129),metavar='1..128'); e.add_argument('--prompt',choices=['basic','steps','split'],help='default: from the adapter run config')
    e.add_argument('--rep-penalty',type=float,default=None,help='default: model generation_config value; training samples with 1.0')
    s=sub.add_parser('sample'); s.add_argument('--data',type=Path,default=Path('train.csv')); s.add_argument('--adapter',type=Path); s.add_argument('--output',type=Path,required=True)
    s.add_argument('--prompt',choices=['basic','steps','split'],default='split'); s.add_argument('--match',default='.*',help='regex on the expression'); s.add_argument('--k',type=int,default=8)
    s.add_argument('--temperature',type=float,default=1.0); s.add_argument('--batch',type=int,default=16); s.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); {'train':train,'predict':predict,'sample':sample}[a.mode](a)
