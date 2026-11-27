# -*- coding: utf-8 -*-
"""在云端融合 MiMo-9B + ad-v2，输出到 /dev/shm（磁盘不够，内存盘 60G）。"""
import os, json, shutil, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = '/root/MiMo-9B'
ADAPTER = '/root/ad-v2'
TOKSRC = '/root/tok2'
OUT = '/dev/shm/rune31_merged'

print('加载基座（CPU, bf16）...', flush=True)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True,
                                             trust_remote_code=True)
print('加载 adapter 并融合...', flush=True)
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
print('保存权重...', flush=True)
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT, max_shard_size='5GB', safe_serialization=True)

# tokenizer 用 tok2（模型目录的 config.json 会让 tokenizer 走多模态路径）
for f in ['tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json',
          'chat_template.jinja', 'special_tokens_map.json']:
    src = os.path.join(TOKSRC, f)
    if not os.path.exists(src):
        src = os.path.join(BASE, f)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(OUT, f))

# 修 eos：config 只有 248044，必须补 248046
cfg_path = os.path.join(OUT, 'config.json')
cfg = json.load(open(cfg_path))
if 'text_config' in cfg:
    cfg['text_config']['eos_token_id'] = [248046, 248044]
    cfg['text_config']['pad_token_id'] = 248046
cfg['eos_token_id'] = [248046, 248044]
json.dump(cfg, open(cfg_path, 'w'), indent=2, ensure_ascii=False)

gen_path = os.path.join(OUT, 'generation_config.json')
gen = {'eos_token_id': [248046, 248044], 'do_sample': True,
       'temperature': 0.6, 'top_k': 20, 'top_p': 0.95, 'pad_token_id': 248046}
json.dump(gen, open(gen_path, 'w'), indent=2, ensure_ascii=False)

total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)
            if os.path.isfile(os.path.join(OUT, f)))
print(f'完成 {total/2**30:.2f} GiB -> {OUT}', flush=True)
print('MERGE_OK', flush=True)
