"""Single-GPU LoRA + GRPO training and deterministic inference."""
import argparse, csv, json, re, time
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
    # from reward import arithmetic_reward, progress_reward
    from reward import arithmetic_reward, progress_reward, verified_reward
    set_seed(a.seed)
    model,tok,bf16=load_base()
    # model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=2*a.rank,target_modules=a.targets.split(','),lora_dropout=0.0,bias='none'))
    if a.init_adapter:  # curriculum stage 2: continue training a saved adapter
        from peft import PeftModel
        # load OUR stage-1 LoRA adapter (trained in this run), not an external model
        model=PeftModel.from_pretrained(model,str(a.init_adapter),is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=a.rank,lora_alpha=2*a.rank,target_modules=a.targets.split(','),lora_dropout=0.0,bias='none'))
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0<n<=CAP
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    all_rows=rows
    # Data filtering (train.csv only): keep the two-operation rows a+b*c, a*b-c, (a-b)*c.
    if a.multiop_only: rows=[r for r in rows if len(re.findall(r'[-+*]',r['expression']))>=2]; print(f'Training rows: {len(rows)}')
    if a.difficulty: rows=[r for r in rows if r['difficulty'] in a.difficulty.split(',')]; print(f'Training rows ({a.difficulty}): {len(rows)}')
    if a.easy_rows:
        import random
        rows=rows+random.Random(a.seed).sample([r for r in all_rows if r['difficulty']=='easy'],a.easy_rows); print(f'Training rows (+{a.easy_rows} easy): {len(rows)}')
    # ds=Dataset.from_list([{'prompt':messages(r['expression']),'answer':int(r['answer'])} for r in rows])
    ds=Dataset.from_list([{'prompt':messages(r['expression'],a.decompose),'answer':int(r['answer'])} for r in rows])
    # 8 completions per prompt; 4 completions per forward/backward microbatch; 2 prompts (16 completions) per step.
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps if a.steps>0 else -1,num_train_epochs=a.epochs,per_device_train_batch_size=4,gradient_accumulation_steps=4,num_generations=8,max_prompt_length=128,max_completion_length=128,learning_rate=a.lr,lr_scheduler_type='cosine',warmup_ratio=0.03,temperature=1.1,top_p=1.0,top_k=None,beta=0.02,loss_type='dr_grpo',num_iterations=1,fp16=not bf16,bf16=bf16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,save_strategy='steps',save_steps=100,save_total_limit=2,report_to='none',remove_unused_columns=False,seed=a.seed)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs={'progress':progress_reward,'starter':arithmetic_reward,'verified':verified_reward}[a.reward],train_dataset=ds)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if a.resume else None)
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2))
    stats={'trainable_parameters':n,'seconds':time.monotonic()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'gpu':torch.cuda.get_device_name(),'steps':trainer.state.global_step,'seed':a.seed,'config':{k:str(v) for k,v in vars(a).items()}}
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats)

def predict(a):
    import torch
    from peft import PeftModel
    model,tok,_=load_base()
    if a.adapter:
        model=PeftModel.from_pretrained(model,str(a.adapter))
        print(f"Adapter parameters: {sum(p.numel() for k,p in model.named_parameters() if 'lora_' in k):,}")
    model.eval(); model.config.use_cache=True
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    if a.limit: rows=rows[:a.limit]
    preds=[]; traces=[]
    for i in range(0,len(rows),a.batch):
        batch=rows[i:i+a.batch]
        # prompts=[tok.apply_chat_template(messages(r['expression']),tokenize=False,add_generation_prompt=True) for r in batch]
        prompts=[tok.apply_chat_template(messages(r['expression'],a.decompose),tokenize=False,add_generation_prompt=True) for r in batch]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids=model.generate(**inputs,max_new_tokens=128,do_sample=False,pad_token_id=tok.pad_token_id,use_cache=True)
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for r,t in zip(batch,texts):
            pred=parse_answer(t); preds.append({'id':r['id'],'answer':pred}); traces.append({'id':r['id'],'completion':t,'prediction':pred})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    if rows and 'answer' in rows[0]:
        acc={}
        for level in ('all','easy','medium','hard'):
            pairs=[(r,p) for r,p in zip(rows,preds) if level=='all' or r['difficulty']==level]
            if pairs: acc[level]=sum(int(r["answer"])==p["answer"] for r,p in pairs)/len(pairs); print(f'{level}: {acc[level]:.2%} (n={len(pairs)})')
        print(f"invalid format: {sum(p['answer']==-999999 for p in preds)}/{len(preds)}")
        a.output.with_suffix('.metrics.json').write_text(json.dumps(acc,indent=2))
    print(f'Saved {len(preds)} predictions to {a.output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',type=Path,default=Path('train.csv')); t.add_argument('--output',type=Path,default=Path('run')); t.add_argument('--steps',type=int,default=0); t.add_argument('--epochs',type=float,default=3); t.add_argument('--rank',type=int,default=7); t.add_argument('--targets',default='q_proj,k_proj,v_proj,o_proj'); t.add_argument('--lr',type=float,default=3e-5); t.add_argument('--reward',default='progress',choices=['progress','starter','verified']); t.add_argument('--multiop-only',action='store_true'); t.add_argument('--resume',action='store_true'); t.add_argument('--seed',type=int,default=42); t.add_argument('--difficulty',default=''); t.add_argument('--init-adapter',type=Path); t.add_argument('--easy-rows',type=int,default=0); t.add_argument('--decompose',action='store_true')
    e=sub.add_parser('predict'); e.add_argument('--data',type=Path,default=Path('validation.csv')); e.add_argument('--adapter',type=Path); e.add_argument('--output',type=Path,default=Path('predictions.csv')); e.add_argument('--batch',type=int,default=16); e.add_argument('--limit',type=int,default=0); e.add_argument('--decompose',action='store_true')
    a=p.parse_args(); (train if a.mode=='train' else predict)(a)
