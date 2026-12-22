"""Create paired, coordinate-free OakInk2 captions and frozen T5 banks for the ABC ablation."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from transformers import T5EncoderModel, T5Tokenizer

ROOT=Path('/inspire/hdd/global_user/ky26130')
SOP=ROOT/'outputs/gen_hand_v2_sop_eval/oak_hand_relabel'
OUT=SOP/'abc_text_20261212'
COORD=ROOT/'gen_hand_offline_data/gen_hand/sliding_coord_v2_reproj/sources/oakink2clip/train'
T5=ROOT/'gen_hand_v2/checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0'

def refine(r):
    left,right=r['left_travel_cm'],r['right_travel_cm']
    side='left' if left>=right else 'right'
    other='right' if side=='left' else 'left'
    if min(left,right)>=8:
        action='Both hands move.'
    else:
        assert min(left,right)<=3 and max(left,right)>=8
        action=f'The {side} hand moves while the {other} wrist stays nearly still.'
    # Directions are wrist motions in the initial camera frame, never object locations.
    dx,dy=r['post_reach_net_right_cm'],r['post_reach_net_up_cm']
    if abs(dx)>=8 and abs(dx)>abs(dy):
        action+=f" The {side} wrist moves "+('right.' if dx>0 else 'left.')
    elif abs(dy)>=8:
        action+=f" The {side} wrist "+('rises.' if dy>0 else 'moves down.')
    return 'Task: '+r['existing_clip_caption'].strip()+' In this segment: '+action

def main():
    OUT.mkdir(exist_ok=True)
    selected={tuple(k) for k in json.loads((SOP/'active_s10_20261212/keep.json').read_text())['windows']}
    unique={}
    rows=defaultdict(list)
    for r in map(json.loads,(SOP/'oak_window_facts_s10.jsonl').open()):
        stem,start,end,length=key=tuple(r[k] for k in ('package_stem','window_start','window_end','source_length'))
        if key not in selected: continue
        selected.remove(key)
        pair=[r['existing_clip_caption'].strip(),refine(r)]
        assert all(t and '<' not in t and 'object A' not in t for t in pair)
        rows[stem].append([start,end,length,*[unique.setdefault(t,len(unique)) for t in pair]])
    assert not selected
    bank=list(unique)
    print('captions',len(bank),'sequences',len(rows),flush=True)
    tok=T5Tokenizer.from_pretrained(T5,local_files_only=True)
    lens=[len(x) for x in tok(bank,padding=False,truncation=False)['input_ids']]
    print('longest',max(lens),'overlength',sum(n>77 for n in lens),flush=True)
    assert max(lens)<=77
    (OUT/'captions.json').write_text(json.dumps(bank,indent=1))
    result={}
    counts=Counter()
    for stem,windows in rows.items():
        p=COORD/(stem+'.npz')
        if p.is_file():
            with np.load(p,allow_pickle=False) as d:
                uv,valid=d['coord_ratio'],d['coord_valid']
        else:
            uv=valid=None
        for start,end,length,ia,ib in windows:
            points=[]
            if uv is not None and start<len(uv):
                for point,ok in zip(uv[start],valid[start]):
                    if ok and np.isfinite(point).all() and (point>=0).all() and (point<=1).all():
                        points.append(point.tolist())
            counts[len(points)]+=1
            result[f'{stem}:{start}']=[end,length,ia,ib,points]
    assert len(result)==14238 and counts[0]<len(result) and max(counts)<=8
    print('supervision',counts,flush=True)
    (OUT/'windows.json').write_text(json.dumps(result))
    model=T5EncoderModel.from_pretrained(T5,local_files_only=True,torch_dtype=torch.bfloat16).eval()
    arr=np.lib.format.open_memmap(OUT/'pending.npy',mode='w+',dtype=np.float16,shape=(len(bank),77,1024))
    with torch.inference_mode():
        for i in range(0,len(bank),48):
            tokens=tok(bank[i:i+48],return_tensors='pt',padding='longest',truncation=False)
            n=tokens.input_ids.shape[1]
            x=model(**tokens).last_hidden_state.float()*tokens.attention_mask[:,:,None]
            assert torch.isfinite(x.half()).all()
            arr[i:i+48,:n]=x.half().numpy()
            arr[i:i+48,n:]=0
            if i%480==0:print('T5',i,flush=True)
    arr.flush()
    (OUT/'pending.npy').replace(OUT/'t5.npy')
    print('READY',flush=True)

if __name__=='__main__':
    main()

