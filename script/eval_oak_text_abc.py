"""CPU-only, one-shot evaluation for the three 4k weights. Optional wait for this run only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,sys,time,argparse
import torch
from script import sop_eval_text_effectiveness as sop

ROOT=Path('/inspire/hdd/global_user/ky26130/outputs')
OUT=ROOT/'gen_hand_v2_sop_eval/oak_hand_relabel/abc_text_20261212'
MIRROR=ROOT/'gen_hand_v2_pilot_mirror'

def bank():
    sys.argv=['train_minimal.py','--exp','0917_xperience_holoassist_full_big_no_latentact','--no-load-llm']
    suite=sop.build_sop_benchmark_suite(sop.build_cfg(sop.parse_args()))
    texts=sop.collect_all_benchmark_prompts(suite)
    cache=ROOT/'gen_hand_v2_sop_eval/cache/t5_sop_benchmark_bank_v1.pt'
    emb,span=sop.load_or_encode_prompt_bank(texts,cache_path=cache,device=torch.device('cpu'))
    return suite,emb,span

def evaluate(arm,path,inputs):
    exp='oak_text_abc_'+arm
    spec=dict(key=arm,title=exp,exp=exp,ckpt=str(path))
    report=sop.evaluate_single_checkpoint(spec,*inputs,device=torch.device('cpu'),
        ddim_steps=10,cfg_scale=3.,include_no_mano0=False,language_only=True)
    if report['step']!=4000:
        raise ValueError(f"Unexpected checkpoint step {report['step']}")
    tmp=OUT/f'{arm}.partial'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(OUT/f'{arm}_eval.json')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-hours',type=float,default=0)
    parser.add_argument('--check-bank',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(16)
    if args.check_bank:
        suite,emb,span=bank()
        print('BANK OK',len(emb),len(suite['axis2_spatial']))
        return
    deadline=time.monotonic()+args.wait_hours*3600
    inputs=None
    for arm in 'abc':
        if (OUT/f'{arm}_eval.json').exists():
            continue
        folder=MIRROR/f'oak_text_abc_{arm}_4k_seed42'
        path=folder/'final_weights_only.ckpt'
        print('Waiting for',path,flush=True)
        while not (path.is_file() and (folder/'training_completed.done').is_file()
                   and path.stat().st_size>0 and time.time()-path.stat().st_mtime>40):
            if time.monotonic()>deadline:
                raise TimeoutError(path)
            time.sleep(60)
        if inputs is None:
            inputs=bank()
        evaluate(arm,path,inputs)
        print('Evaluated',arm,flush=True)
    rows=['arm,step,hand_flip_pct,steer_mm,steer_win_pct,verb_rules,prior_pct']
    for arm in 'abc':
        r=json.loads((OUT/f'{arm}_eval.json').read_text())
        rows.append(','.join(map(str,[arm,r['step'],r['hand']['hand_flip_win_pct'],
            r['target']['pure_text_steer_gain_mm'],r['target']['pure_text_win_pct'],
            r['verb']['rules_passed'],r['prior']['anti_prior_pass_pct']])))
    (OUT/'comparison.csv').write_text('\n'.join(rows)+'\n')
    print('ABC COMPLETE')

if __name__=='__main__':
    main()

