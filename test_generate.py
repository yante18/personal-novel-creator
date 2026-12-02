"""
加载 model_train.py 训练出的 transformer_char.pth，做两件测试：
1) 在验证集上算 loss / 困惑度（模型到底学到多少）
2) 给几个开头，让它按字符逐字续写（temperature + top-k 采样）

不改动 model_train.py，只用 import 复用它的模型类和切分函数。
"""
import json
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model_train import (
    DecoderTransformer, CharSeqDataset,
    load_vocab, load_raw_text, split_train_val_by_chapter, text2ids,
    DEVICE, SEQ_LEN, N_EMBD, N_HEAD, N_LAYER, DROPOUT,
    BOS, EOS, PAD, UNK, VAL_RATIO,
)

CKPT_PATH = "transformer_char.pth"


def build_model(vocab, pad_id):
    """必须和训练时完全同一套超参，否则 state_dict 的 shape 对不上，load 会报 size mismatch。"""
    return DecoderTransformer(
        vocab_size=len(vocab),
        seq_len=SEQ_LEN,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
        pad_id=pad_id,
    ).to(DEVICE)


@torch.no_grad()
def eval_loss(model, vocab):
    """验证集 loss 与困惑度：困惑度 = exp(loss)，可理解为'每一步在多少个字符里犹豫'。"""
    raw_text = load_raw_text()
    _, val_text = split_train_val_by_chapter(raw_text, VAL_RATIO)
    val_ids = text2ids(val_text, vocab)
    val_ds = CharSeqDataset(val_ids, vocab, SEQ_LEN)
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, drop_last=False)

    model.eval()
    total = 0.0
    for src, label in loader:
        src, label = src.to(DEVICE), label.to(DEVICE)
        _, loss = model(src, label)
        total += loss.item()
    avg = total / len(loader)
    return avg, math.exp(avg)


@torch.no_grad()
def generate(model, vocab, idx2char, prompt, max_new=120, temperature=0.8, top_k=20,
             repetition_penalty=0.6):
    """自回归续写：每次只取最后一个位置的 logits，采样出下一个字符再接回序列。"""
    model.eval()
    unk_id = vocab[UNK]
    eos_id = vocab[EOS]
    # 训练时每段都以 <bos> 开头，推理也必须补上，否则位置编码的语义和训练时不一致
    ids = [vocab[BOS]] + [vocab.get(c, unk_id) for c in prompt]
    ctx = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    out_chars = []
    for _ in range(max_new):
        ctx_crop = ctx[:, -SEQ_LEN:]          # 模型位置编码只有 SEQ_LEN 个，超长必须裁掉最左边
        logits, _ = model(ctx_crop)
        logits = logits[:, -1, :].clone()     # 只要最后一个时间步的分布 → (1, V)

        # 重复惩罚：把最近 40 个字符的 logits 逐个压低，
        # 专门治上一版那种"你们……你们……"刷屏；只压不封，形成"轮转"而非硬禁
        if repetition_penalty and repetition_penalty > 0:
            for tid in set(ctx[0, -40:].tolist()):
                logits[0, tid] -= repetition_penalty

        if temperature and temperature > 0:
            logits = logits / temperature     # 温度 <1 更保守更通顺，>1 更随机更易乱

        if top_k and top_k > 0:
            k = min(top_k, logits.size(-1))
            kth = torch.topk(logits, k).values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        if next_id.item() == eos_id:          # 采样到 <eos> 表示模型认为这段写完了
            break
        out_chars.append(idx2char.get(next_id.item(), ""))
        ctx = torch.cat([ctx, next_id], dim=1)

    return "".join(out_chars)


def main():
    vocab, idx2char = load_vocab()
    model = build_model(vocab, vocab[PAD])
    state = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    print(f"权重加载成功：{CKPT_PATH}  参数量 {sum(p.numel() for p in model.parameters()):,}")

    val_loss, ppl = eval_loss(model, vocab)
    print(f"验证集 loss: {val_loss:.4f} | 困惑度: {ppl:.1f}")

    # 原来那三个开头（"第1章 穿越伊始"）属于旧语料 dp1.txt，换成红楼梦风格
    prompts = [
        "却说",
        "话说贾母",
        "只见宝玉",
    ]
    for prompt in prompts:
        print("\n" + "=" * 50)
        print(f"开头：{prompt!r}")
        for temp in (0.5, 0.8, 1.0):
            text = generate(model, vocab, idx2char, prompt, max_new=100, temperature=temp, top_k=20)
            print(f"\n[temperature={temp}] 续写 {len(text)} 字：")
            print(prompt + text)


if __name__ == "__main__":
    main()
