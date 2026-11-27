# -*- coding: utf-8 -*-
"""FinchAI-Rune3.1-Preview 云端训练脚本（CUDA / RTX PRO 6000 96G）。

和本地那套的区别：
- 不需要 MEM_CAP / 安全阀，显存大
- 用 bf16 + TF32（Ampere 以上）+ SDPA/flash-attention
- 支持 32K 序列（MiMo 是混合线性注意力，24 层线性 + 8 层 full，比标准 Transformer 省）

用法：
    python train_cloud.py --data train.jsonl --out ./adapters-rune31 --epochs 2
"""
import os, json, math, time, argparse, random, gc
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType

MDL = 'XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B'
DATA = './train.jsonl'
OUT = './adapters-rune31'
MAX_LEN = 32768
ACCUM = 4
LR = 1e-4
EPOCHS = 2.0
SEED = 2026

ap = argparse.ArgumentParser()
ap.add_argument('--data', default=DATA)
ap.add_argument('--out', default=OUT)
ap.add_argument('--model', default=MDL)
ap.add_argument('--epochs', type=float, default=EPOCHS)
ap.add_argument('--lr', type=float, default=LR)
ap.add_argument('--max-len', type=int, default=MAX_LEN)
ap.add_argument('--accum', type=int, default=ACCUM)
ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--limit-steps', type=int, default=0)
ap.add_argument('--smoke', action='store_true', help='只跑 5 步验证环境')
ap.add_argument('--init-adapter', default='', help='从已有 adapter 继续训（续训用）')
ap.add_argument('--tokenizer', default='', help='tokenizer 目录；留空则用 --model 目录。'
                                               'MiMo 的 config.json 会让 tokenizer 走多模态路径返回 0 token，'
                                               '所以建议把 tokenizer 五个文件单独放一个目录传进来')
args = ap.parse_args()

DEV = 'cuda'
torch.manual_seed(SEED)
random.seed(SEED)


class ChatDS(Dataset):
    """只对 assistant 段算 loss。

    MiMo 的模板和 Qwen3.5 一致：<|im_start|>assistant\n<think>...</think>\n\n正文<|im_end|>
    工具调用段也必须算 loss（否则学不会格式）。
    """

    A_START = '<|im_start|>assistant\n'
    A_END = '<|im_end|>'

    def __init__(self, path, tok, max_len):
        self.rows = [json.loads(l) for l in open(path, encoding='utf-8')]
        self.tok = tok
        self.max_len = max_len
        self.skipped = 0

    def __len__(self):
        return len(self.rows)

    def _segments(self, text):
        segs, pos = [], 0
        while True:
            i = text.find(self.A_START, pos)
            if i < 0:
                if pos < len(text):
                    segs.append((text[pos:], False))
                break
            if i > pos:
                segs.append((text[pos:i], False))
            j = i + len(self.A_START)
            if text.startswith('<think>', j):
                j += len('<think>')          # 开口标记 mask 掉
            k = text.find(self.A_END, j)
            end = (k + len(self.A_END)) if k >= 0 else len(text)
            segs.append((text[i + len(self.A_START):end], True))
            pos = end
        return segs

    def __getitem__(self, idx):
        r = self.rows[idx]
        text = self.tok.apply_chat_template(r['messages'], tools=r.get('tools'),
                                            tokenize=False, add_generation_prompt=False,
                                            enable_thinking=True)
        ids, labels = [], []
        for seg, keep in self._segments(text):
            sub = self.tok(seg, add_special_tokens=False)['input_ids']
            ids += sub
            labels += (sub if keep else [-100] * len(sub))
        if len(ids) > self.max_len:
            ids = ids[:self.max_len]
            labels = labels[:self.max_len]
        if len(ids) < 8:
            self.skipped += 1
            ids = ids or [0]
            labels = labels or [-100]
        if all(l == -100 for l in labels):
            labels = list(ids)
        return torch.tensor(ids), torch.tensor(labels)


def collate(batch):
    L = max(len(x[0]) for x in batch)
    pad = 0
    ids = torch.full((len(batch), L), pad, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, :len(a)] = a
        lab[i, :len(b)] = b
    return ids, lab


def main():
    print(f'torch {torch.__version__}  cuda={torch.cuda.is_available()}', flush=True)
    if torch.cuda.is_available():
        print(f'  GPU: {torch.cuda.get_device_name(0)}  '
              f'{torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GiB', flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # ★ MiMo 的模板在单独的 chat_template.jinja 里，tokenizer_config.json 没内嵌，
    #   AutoTokenizer 加载后 chat_template 是空的 → apply_chat_template 返回空串 → 长度 0
    if not getattr(tok, 'chat_template', None):
        _p = os.path.join(args.model, 'chat_template.jinja')
        if os.path.exists(_p):
            tok.chat_template = open(_p, encoding='utf-8').read()
            print('已补 chat_template（从 chat_template.jinja）', flush=True)
        else:
            raise SystemExit('找不到 chat_template.jinja，无法渲染')
    print('加载模型...', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation='sdpa', trust_remote_code=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj'],
        task_type=TaskType.CAUSAL_LM)
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f'↻ 从 {args.init_adapter} 继续训', flush=True)
    else:
        model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    model.to(DEV)
    print(f'显存 {torch.cuda.memory_allocated()/2**30:.2f} GiB', flush=True)

    ds = ChatDS(args.data, tok, args.max_len)
    print(f'数据集 {len(ds)} 条', flush=True)
    dl = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate,
                    num_workers=0, pin_memory=True)   # 服务器上多 worker 容易 fork 卡死

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = math.ceil(len(ds) / args.accum)
    total = int(steps_per_epoch * args.epochs)
    if args.smoke:
        total = 5
    sched = get_cosine_schedule_with_warmup(opt, int(total * 0.03), total)

    os.makedirs(args.out, exist_ok=True)
    step, t0, run, nan_cnt, micro = 0, time.time(), 0.0, 0, 0
    model.train()
    for epoch in range(int(args.epochs) + 1):
        for ids, lab in dl:
            ids, lab = ids.to(DEV), lab.to(DEV)
            out = model(input_ids=ids, labels=lab)
            bad = torch.isnan(out.loss) or torch.isinf(out.loss)
            if bad:
                nan_cnt += 1
                del out
            else:
                (out.loss / args.accum).backward()
                run += out.loss.item()
                del out
            micro += 1
            # ★ 不管好坏都要推进 micro，否则 NaN 样本会让 step 永远不动（踩过）
            if micro >= args.accum:
                if not bad:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step(); sched.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
                step += 1
                if step % 5 == 0 or step <= 3:
                    el = time.time() - t0
                    mem = torch.cuda.max_memory_allocated() / 2**30
                    print(f'  step {step:>4}/{total}  loss {run/max(1,(step*args.accum)):.4f}  '
                          f'{el/step:.2f}s/步  峰值 {mem:.1f} GiB  NaN {nan_cnt}', flush=True)
                run = 0.0
                if step % 50 == 0:
                    model.save_pretrained(args.out)
                    json.dump({'step': step, 'total': total}, open(os.path.join(args.out, 'state.json'), 'w'))
                    print(f'    · 已保存 step {step}', flush=True)
                if args.limit_steps and step >= args.limit_steps:
                    break
                if step >= total:
                    break
        if step >= total or (args.limit_steps and step >= args.limit_steps):
            break

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out) if args.smoke else None
    json.dump({'step': step, 'total': total, 'finished': True},
              open(os.path.join(args.out, 'state.json'), 'w'))
    print(f'\n✓ 训练结束 {step} 步，用时 {(time.time()-t0)/60:.1f} 分钟', flush=True)
    print(f'  adapter → {args.out}', flush=True)
    print(f'  跳过的空样本 {ds.skipped}，NaN 样本 {nan_cnt}', flush=True)


if __name__ == '__main__':
    main()
