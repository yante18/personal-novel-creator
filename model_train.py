import json
import math
import re
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader   # 修正：torch.utils.data，类名是 Dataset（原来写成 date / Dateset）

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_PATH = "vocab.json"
IDX2CHAR_PATH = "idx2char.json"
CORPUS_PATH = "scrapy01/hongloumeng.txt"    # 换语料：原来指向 scrapy01/dp1.txt（那本穿越文）

SEQ_LEN = 384        # 128 太短：红楼对话常跨几百字；384 能覆盖多数完整对话段
BATCH_SIZE = 64      # 5070 Ti 12G 显存够，梯度估计更稳
LR = 4e-4            # 配合 warmup 起步，比原来固定 3e-4 略高
EPOCHS = 30          # 上限放宽，真正停在哪轮交给下面的早停决定
VAL_RATIO = 0.1
SEED = 42

N_EMBD = 384         # 容量 256 → 384，模型约 5.5M → 14M 参数
N_HEAD = 6           # 384 / 6 = 64 维每头，必须整除
N_LAYER = 6          # 4 → 6 层，更深更会建模句间关系
DROPOUT = 0.1

# 学习率调度（warmup + cosine）与早停
WARMUP_STEPS = 300   # 前 300 步线性升温，避免开局大 lr 把 embedding 冲乱
MIN_LR_RATIO = 0.1   # 余弦衰减到初始 lr 的 10%，不是降到 0
PATIENCE = 3         # 验证集连续 3 轮不改善就停

BOS = "<bos>"
EOS = "<eos>"
PAD = "<pad>"
UNK = "<unk>"

random.seed(SEED)
torch.manual_seed(SEED)     # 只设 random.seed 管不到 torch：参数初始化、dropout 掩码用的是 torch 自己的随机数


def load_vocab():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(IDX2CHAR_PATH, "r", encoding="utf-8") as f:
        idx2char = json.load(f)
    # JSON 的键只能是字符串，读回来是 {"0": "<pad>", ...}；不转 int 的话 idx2char[5] 会 KeyError
    idx2char = {int(k): v for k, v in idx2char.items()}
    return vocab, idx2char


def load_raw_text():
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        lines = []
        for line in f:
            line = line.strip()      # 去行尾换行和首尾空白，否则 "\n" 会变成一个字符进词表
            if not line:
                continue
            # 网站自动生成的【简介】是 AI 摘要，不是原著，训练语料里同样要剔除
            if line.startswith("【简介】"):
                continue
            lines.append(line)
    # 修正：用 "\n" 连接而不是 ""。原来用 "" 会把 "第1章 穿越伊始" 和正文粘成一行，
    # 后面就切不出干净的章节边界。
    return "\n".join(lines)


def split_train_val_by_chapter(text, val_ratio=0.1):
    """按章节划分训练集和验证集：打乱的是章节顺序，不是单个字符。"""
    # 修正：加捕获组括号 + 只匹配标题那一行。没括号时 re.split 把标题整个吃掉，
    # 列表里只剩正文片段，循环里 parts[i] 拿到的其实是正文。
    # 红楼梦的章节头是 "===== 第一回 … ====="（中文数字 + 前后等号），
    # 原来的 r"^(第\d+章[^\n]*)\n" 零命中，会导致 chapters 为空、训练集为空、loss 除零
    parts = re.split(r"^===== (第[一二三四五六七八九十百零〇]+回[^\n]*) =====\n", text, flags=re.M)
    # parts = [前言, 标题1, 正文1, 标题2, 正文2, ...]，所以标题在奇数位、正文在偶数位
    chapters = []
    for i in range(1, len(parts) - 1, 2):    # 修正：上限 len-1，否则最后一次 parts[i+1] 越界
        title = parts[i]
        content = parts[i + 1]
        if not content.strip():
            continue
        # 修正：存成字符串而不是 (title, content) 元组，元组没法 "".join
        chapters.append(title + "\n" + content + "\n")
    random.shuffle(chapters)
    split_pos = int(len(chapters) * (1 - val_ratio))
    train_chaps = chapters[:split_pos]
    val_chaps = chapters[split_pos:]
    return "".join(train_chaps), "".join(val_chaps)


def text2ids(text, vocab):
    """将文本转为id序列"""
    unk_id = vocab[UNK]
    # 逐字符查表，查不到就用 unk 兜底，所以输出长度恒等于输入长度
    return [vocab.get(c, unk_id) for c in text]


class CharSeqDataset(Dataset):      # 修正：这里必须写 class，写 def 就变成普通函数，Dataset 协议全部失效
    """字符级序列数据集：把一整串 id 切成定长窗口，每段自带 <bos>/<eos>。"""

    def __init__(self, id_list, vocab, seq_len):
        super().__init__()
        self.vocab = vocab
        self.seq_len = seq_len
        self.bos_id = vocab[BOS]
        self.eos_id = vocab[EOS]
        self.pad_id = vocab[PAD]
        self.samples = []
        max_content = seq_len - 2        # 留两个位置给 <bos> 和 <eos>
        # 步长取段长的一半：相邻窗口重叠，样本数约翻倍，
        # 缓解 SEQ_LEN 从 128 拉到 384 后每轮步数骤减、模型更新次数不够的问题
        stride = max(1, max_content // 2)
        for start in range(0, len(id_list), stride):
            chunk = id_list[start:start + max_content]
            if len(chunk) == 0:
                continue
            src = [self.bos_id] + chunk + [self.eos_id]
            label = src[1:] + [self.pad_id]      # 目标 = 下一个字符；末位没有"下一个"，先塞 pad
            if len(src) < seq_len:
                pad_num = self.seq_len - len(src)
                src += [self.pad_id] * pad_num
                label += [self.pad_id] * pad_num  # src 和 label 必须等长，否则 view(B*T) 对不上
            self.samples.append((
                torch.tensor(src, dtype=torch.long),      # Embedding / cross_entropy 都要求 int64
                torch.tensor(label, dtype=torch.long)
            ))

    def __len__(self):
        # Dataset 协议方法之一：DataLoader 用它算一个 epoch 有多少个 batch
        return len(self.samples)

    def __getitem__(self, idx):
        # Dataset 协议方法之二：DataLoader 靠它取第 idx 条，shuffle=True 时 idx 是乱序的
        return self.samples[idx]


class MultiHeadAttention(nn.Module):
    """多头自注意力机制"""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        assert n_embd % n_head == 0      # 不整除时 head_dim 会丢余数，多头拼不回原维度
        self.n_head = n_head
        self.head_dim = n_embd // n_head     # 每个头分到的维度，256//4 = 64
        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd)     # 一次算出 Q/K/V 三份，省两个 bias 和两次启动开销
        self.out_proj = nn.Linear(n_embd, n_embd)         # 多头拼回之后再混一次信息
        self.dropout = nn.Dropout(dropout)                # 作用是注意力的权重矩阵上，不是特征上

    def forward(self, x, mask):
        B, T, C = x.shape
        qkv = self.qkv_proj(x).split(C, dim=-1)   # 把最后一维 3C 沿最后一维等分 3 段，正好是 q/k/v
        q, k, v = qkv

        # (B,T,C) → (B,T,H,D) 拆头 → (B,H,T,D) 把头提到前面，这样每个头各自算自己的 T×T 相关性
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        attention_score = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)   # (B,H,T,T)
        # sqrt(D) 缩放：不缩放的话 D 越大点积越大，softmax 会饱和成 one-hot，梯度≈0
        attention_score = attention_score.masked_fill(mask == 0, float("-inf"))
        # 上三角（未来位置）置 -inf，softmax 之后权重≈0，模型看不到后面；tril 含对角线，所以至少能看到自己
        attn_weight = F.softmax(attention_score, dim=-1)
        attn_weight = self.dropout(attn_weight)
        out = attn_weight @ v                    # 按权重加权求和 V → (B,H,T,D)

        out = out.transpose(1, 2).contiguous().view(B, T, C)   # 头拼回 C 维；contiguous 不能省，转置后内存不连续不能直接 view
        out = self.out_proj(out)
        out = self.dropout(out)
        return out


class TransformerBlock(nn.Module):
    """Pre-LN 结构（GPT 那一套）：先归一化再进子层，残差直通。"""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)      # 注意力子层自己的 LN，不能和下面那个共用
        self.attn = MultiHeadAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)      # MLP 子层自己的 LN
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # 先升维 4 倍做非线性变换
            nn.GELU(),                       # 比 ReLU 平滑，负区间也有小梯度
            nn.Linear(4 * n_embd, n_embd),   # 再降回原维度
            nn.Dropout(dropout)
        )

    def forward(self, x, mask):          # 修正：这行原来顶格写，等于提前结束类体，Block 里根本没有 forward
        x = x + self.attn(self.ln1(x), mask)     # 残差：路径直通，梯度不容易消失
        x = x + self.mlp(self.ln2(x))
        return x


class DecoderTransformer(nn.Module):

    def __init__(self, vocab_size, seq_len, n_embd, n_head, n_layer, dropout, pad_id):
        super().__init__()
        self.seq_len = seq_len
        self.pad_id = pad_id                 # 修正：pad_id 从外面传进来，forward 里才不会 NameError
        self.token_emb = nn.Embedding(vocab_size, n_embd)     # 字符 → 向量
        self.pos_emb = nn.Embedding(seq_len, n_embd)          # 可学习位置编码，跟着训练更新（sin/cos 则是固定常量）
        self.drop = nn.Dropout(dropout)
        # 必须用 nn.ModuleList：普通 list 不会被注册成子模块，参数不会出现在 model.parameters() 里，等于白练
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, dropout) for _ in range(n_layer)
        ])
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)          # 输出层：每个位置映射回词表大小的 logits

        # register_buffer：不参与梯度、但会跟着 .to(device) 一起搬走的下三角常量
        self.register_buffer("tril", torch.tril(torch.ones(seq_len, seq_len)))

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_emb(idx)                           # (B,T) → (B,T,C)
        pos = torch.arange(T, device=idx.device)                # 0..T-1，跟 idx 放同一个设备
        pos_emb = self.pos_emb(pos)                             # (T,C)，广播加到 batch 上
        x = tok_emb + pos_emb                                   # 相加不是拼接，所以两者维度都必须是 C
        x = self.drop(x)

        mask = self.tril[: T, : T]                              # 从最大窗口里切出当前 T 的下三角
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln_final(x)
        logits = self.lm_head(x)                                # 修正：原来漏了这一行，后面直接用 logits 就 NameError

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)                 # (B,T,V) → (B*T,V)
            targets_flat = targets.view(B * T)                  # (B,T)   → (B*T,)
            # ignore_index：label 里是 pad 的位置不参与梯度，只有真实字符才产生 loss
            loss = F.cross_entropy(logits_flat, targets_flat, ignore_index=self.pad_id)
        return logits, loss


if __name__ == "__main__":
    vocab, idx2char = load_vocab()
    PAD_ID = vocab[PAD]              # 修正：原来写 vocab[PDA]，拼错直接 KeyError
    vocab_size = len(vocab)
    print(f"词表大小 {vocab_size}")

    raw_text = load_raw_text()
    train_text, val_text = split_train_val_by_chapter(raw_text, VAL_RATIO)   # 打乱的是章节，不是字符
    train_ids = text2ids(train_text, vocab)
    val_ids = text2ids(val_text, vocab)
    print(f"train tokens: {len(train_ids)}, val tokens: {len(val_ids)}")

    train_ds = CharSeqDataset(train_ids, vocab, SEQ_LEN)
    val_ds = CharSeqDataset(val_ids, vocab, SEQ_LEN)
    # 修正：原来这里没建 loader，下面直接 for ... in train_loader 会 NameError
    # drop_last=True：训练时丢掉最后不足一个 batch 的尾巴，避免 loss 均值被小 batch 拉偏
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    print(f"train samples: {len(train_ds)}, val samples: {len(val_ds)}")

    model = DecoderTransformer(
        vocab_size=vocab_size,
        seq_len=SEQ_LEN,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        dropout=DROPOUT,
        pad_id=PAD_ID
    ).to(DEVICE)

    # weight_decay：给参数加 L2 惩罚，抑制 87 万字语料上的过拟合
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # warmup + cosine：先线性升到 LR，再按余弦曲线降到 MIN_LR_RATIO * LR。
    # 固定 lr 到后期容易在最优解附近来回跳，衰减后 val_loss 通常能再降一截
    total_steps = len(train_loader) * EPOCHS

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS               # 线性升温
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        progress = min(1.0, progress)
        # 余弦从 1 平滑降到 MIN_LR_RATIO
        return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val = float("inf")    # 记录历史最佳验证 loss
    bad_epochs = 0             # 连续没改善的轮数，用于早停

    for epoch in range(EPOCHS):
        model.train()
        train_loss_sum = 0.0
        for src, label in train_loader:
            src, label = src.to(DEVICE), label.to(DEVICE)
            logits, loss = model(src, label)
            optimizer.zero_grad()      # 清掉上一步的梯度，不清会累加
            loss.backward()            # 反向传播算梯度
            optimizer.step()           # 按梯度更新参数
            scheduler.step()           # 每个 batch 推进一步学习率调度
            train_loss_sum += loss.item()      # .item() 取 python 浮点数，避免把计算图一起累加导致显存爆
        avg_train_loss = train_loss_sum / len(train_loader)

        model.eval()                   # 切到 eval：关掉 dropout
        val_loss_sum = 0.0
        with torch.no_grad():          # 修正：原来写 torch.nograd()，拼错
            for src, label in val_loader:
                src, label = src.to(DEVICE), label.to(DEVICE)
                _, loss = model(src, label)
                val_loss_sum += loss.item()
        avg_val_loss = val_loss_sum / len(val_loader)

        print(f"Epoch {epoch+1:02d} | train_loss: {avg_train_loss:.4f} | "
              f"val_loss: {avg_val_loss:.4f} | lr: {scheduler.get_last_lr()[0]:.2e}")

        # 只在验证集变好时落盘：上一版存的是第 20 轮（已过拟合）的权重，不是最优权重
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), "transformer_char.pth")
            print(f"  ↑ 最佳验证 loss 更新为 {best_val:.4f}，权重已保存")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"验证集连续 {PATIENCE} 轮没有改善，提前停止训练")
                break

    print(f"训练结束，最佳 val_loss: {best_val:.4f}，权重保存：transformer_char.pth")
