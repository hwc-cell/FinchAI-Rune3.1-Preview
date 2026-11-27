# FinchAI-Rune3.1-Preview

> 底座 [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B)（小米，MIT）
> 256K 原生上下文 · 混合线性注意力 · LoRA 微调后融合
> **f16 完整权重 16.69 GiB**

## 这一版的变化

上一版 Rune3 是 `MiniCPM5-2B` + 本地 16G 内存训的，天花板很明显：
上下文只能到 1024 token、模型只有 2.5B、稍微复杂的概念就串。

这一版换成小米的 **MiMo-V2.6-Distill-Qwen-9B**，第一次上云端训练（RTX PRO 6000 96G），
原生 256K 上下文，参数量 3.6 倍。

## 训练

```
底座      MiMo-V2.6-Distill-Qwen-9B（9.01B，混合线性注意力：24 层 linear + 8 层 full）
数据      1272 条 + 40 条专项修复
LoRA      r=32 / alpha=64 / 7 个投影层 / 58.2M 可训练参数（0.65%）
序列      32768
精度      bf16 + TF32
```

两段训练：

| 阶段 | 步数 | lr | loss |
|---|---|---|---|
| 主训练 | 250 / 318 | 1e-4 | 0.2324 → 0.0044 |
| 专项修复 | 200 | 2e-5 | 0.0000 |

## 数据构成

| 类别 | 条数 |
|---|---|
| multiturn | 302（含 40 条短问句修复） |
| notool | 219 |
| code | 210 |
| chat | 200 |
| call | 113 |
| ask | 82 |
| identity | 78 |
| refuse | 74 |
| longctx | 35（8K～15K token 的长文档问答） |

## 实测

### 修掉的缺陷：短问句把「思考」当「正文」输出

主训练完成后实测 6 轮对话，**有 4 轮输出的是元思考口吻**：

```
用户：不是偶发，是一直慢
错误输出：'持续慢说明不是瞬时故障...要引导他看基线对比和容量水位...'  ← 心里想的话，还重复一遍
```

约 50% 概率触发，**问句越短越容易崩**。根因是训练数据里 `reasoning_content`
常写成「要引导他…」「该给出清单」这种站在外面评价自己的元描述。

补 40 条「短问句 + 元思考 → 实答」样本续训 200 步后，**3/3 全部正常**：

```
用户：不是偶发，是一直慢
输出：那就不是偶发，是持续性问题，得按"稳定变慢"来查。先确认慢的入口...
```

### 6 轮对话

接口变慢排查场景，6 轮全部给出不同维度的回答，无重复、无崩塌：

| 轮 | 用户 | 回复要点 |
|---|---|---|
| 1 | 接口突然变慢怎么查 | P99/错误率/QPS，按链路往下钻 |
| 2 | 不是偶发，是一直慢 | 结构性问题，找瓶颈点：慢查询、锁等待、连接池 |
| 3 | 日志里没报错 | 慢请求往往不抛异常，看耗时分布 |
| 4 | 那看什么指标 | P99/错误率/QPS/资源水位 |
| 5 | 如果 CPU 不高呢 | 转到等待：IO、网络 RTT、锁、线程排队 |
| 6 | 行，我去看看 | 从 P99 与 P50 差值入手 |

### 工具调用

```
用户：看下 /srv/app/releases/2026 目录里有什么
输出：<tool_call><function=list_files><parameter=path>/srv/app/releases/2026</parameter></function></tool_call>
```

参数逐字符照抄，不缩写。**注意 MiMo 用的是 Qwen 风格**（`<function=名>` + `<parameter=键>`），
不是 MiniCPM 那种 `<function name="x">`。

### 概念辨析

雪崩 / 穿透 / 击穿的解法已经分开（上一版会把布隆过滤器混进雪崩）：

```
穿透 → 布隆过滤器 / 缓存空值
击穿 → 互斥锁 / 逻辑过期
雪崩 → 随机过期时间 / 多级缓存
```

## 快速开始

```bash
pip install "transformers>=5.20" torch accelerate
```

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

mid = "whcl412/FinchAI-Rune3.1-Preview"
tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    mid, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True).eval()

msgs = [{"role": "system",
         "content": "你是 FinchAI-Rune3.1，一个跑在本地的助手。回答简洁直接。\n思考过程必须用中文写。"},
        {"role": "user", "content": "你好"}]

text = tok.apply_chat_template(msgs, tokenize=False,
                               add_generation_prompt=True, enable_thinking=True)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=256, do_sample=True, temperature=0.3,
                     top_p=0.9, repetition_penalty=1.05,
                     eos_token_id=[248046, 248044], pad_token_id=248046)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False))
```

## 三个必踩的坑

**1. eos 有两个 token，config.json 只写了一个**

| token | id | 含义 |
|---|---|---|
| `<|endoftext|>` | 248044 | 文档级 |
| `<|im_end|>` | **248046** | 对话轮次 |

只读 `model.config.eos_token_id`（248044）会导致**生成永不停止**。
必须显式传 `eos_token_id=[248046, 248044]`，或用 `GenerationConfig.from_pretrained()`。

**2. tokenizer 必须单独加载**

MiMo 是 `Qwen3_5ForConditionalGeneration`（带视觉塔），如果从**完整模型目录**加载 tokenizer，
`config.json` 会让 `AutoTokenizer` 走多模态 processor 路径，导致 **encode 返回 0 个 token**。

解法：把 tokenizer 五个文件单独放一个目录再加载。

```python
tok = AutoTokenizer.from_pretrained("./tokenizer_only", trust_remote_code=True)
```

**3. 工具调用是 Qwen 风格**

`<tool_call><function=名><parameter=键>值</parameter></function></tool_call>`
解析时别按 MiniCPM 的 `<function name="x">` 去找。

## 已知问题

1. **雪崩的解法里偶尔冒出「互斥锁」** —— 那是击穿的解法，概念边界还没完全干净
2. **训练 loss 掉到 0.0044** —— 1272 条数据 + r=32，过拟合迹象明显，
   换全新领域的题可能不如预期
3. **长上下文只用 8~15K 训过** —— 原生支持 256K，但训练没覆盖那个长度，
   真扔一份 10 万字文档进去，效果未验证
4. **没装 `flash-linear-attention` / `causal_conv1d`** —— 走参考实现，
   推理速度比优化版慢，但结果正确

## 许可

底座 MiMo-V2.6 为 MIT 许可，本模型同样适用。

## 相关

- 底座：[XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B)
- 上一版：[whcl412/FinchAI-Rune3](https://huggingface.co/whcl412/FinchAI-Rune3)
- 更早：[whcl412/FinchAI-Rune3-Preview](https://huggingface.co/whcl412/FinchAI-Rune3-Preview)
