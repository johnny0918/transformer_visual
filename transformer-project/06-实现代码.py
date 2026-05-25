"""
简易Transformer实现 - 从零构建"Attention Is All You Need"
======================================================
适用对象：大模型零基础学习者
运行方式：python 06-实现代码.py
依赖：pip install torch numpy tqdm

本文件包含：
  1. 所有Transformer组件（Embedding → Encoder → Decoder → Transformer）
  2. 训练循环
  3. 交互式翻译推理
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm


# ============================================================
# 第1层：Embedding（词嵌入）
# ============================================================
class Embedding(nn.Module):
    """将词索引映射为稠密向量
    
    输入：(B, S) → 输出：(B, S, d_model)
    其中 B=batch_size, S=seq_len
    """
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
    
    def forward(self, x):
        return self.emb(x) * math.sqrt(self.emb.embedding_dim)
    
    def extra_repr(self):
        return f"vocab_size={self.emb.num_embeddings}, d_model={self.emb.embedding_dim}"


# ============================================================
# 第2层：PositionalEncoding（位置编码）
# ============================================================
class PositionalEncoding(nn.Module):
    """使用正余弦函数注入位置信息
    
    每个位置的编码 = 词嵌入 + 位置编码
    位置编码是固定的（不参与训练）
    """
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # 生成位置编码矩阵 (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算分母: 1/10000^(2i/d_model) 用对数避免数值下溢
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * 
            (-math.log(10000.0) / d_model)
        )
        
        # 偶数位置用sin, 奇数位置用cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # (1, max_len, d_model) 方便广播
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)  # 不作为模型参数
    
    def forward(self, x):
        # x: (B, S, d_model)
        # 只取到当前序列长度
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================
# 第3层：ScaledDotProductAttention（缩放点积注意力）
# ============================================================
class ScaledDotProductAttention(nn.Module):
    """核心注意力计算
    
    公式: Attention(Q,K,V) = softmax(Q·K^T / √d_k) · V
    
    输入: Q,K,V = (B, h, S, d_k)
    输出: (B, h, S, d_k), (B, h, S, S) 注意力权重
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        
        # 1. Q·K^T: 每个Q和所有K计算相似度
        scores = torch.matmul(Q, K.transpose(-2, -1))
        # scores: (B, h, S, S)
        
        # 2. 缩放: 防止点积值过大导致softmax梯度消失
        scores = scores / math.sqrt(d_k)
        
        # 3. 掩码（可选）: 将未来位置设为 -inf
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 4. Softmax: 归一化为概率
        attn_weights = F.softmax(scores, dim=-1)
        
        # 5. 加权求和
        output = torch.matmul(attn_weights, V)
        # output: (B, h, S, d_k)
        
        return output, attn_weights


# ============================================================
# 第4层：MultiHeadAttention（多头注意力）
# ============================================================
class MultiHeadAttention(nn.Module):
    """多头注意力包装器
    
    1. 将Q/K/V拆分成h个头
    2. 每个头独立计算注意力
    3. 拼接所有头的输出
    4. 线性变换到d_model维
    """
    def __init__(self, d_model, h, dropout=0.1):
        super().__init__()
        assert d_model % h == 0, "d_model必须能被h整除"
        
        self.h = h
        self.d_k = d_model // h  # 每个头的维度
        
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        
        self.attention = ScaledDotProductAttention()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        
        # 1. 线性变换 + 重塑为多头形状
        # (B, S, d_model) → (B, h, S, d_k)
        Q = self.W_Q(Q).view(B, -1, self.h, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(B, -1, self.h, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(B, -1, self.h, self.d_k).transpose(1, 2)
        
        # 2. 计算注意力
        output, attn = self.attention(Q, K, V, mask)
        
        # 3. 拼接所有头: (B, h, S, d_k) → (B, S, d_model)
        output = output.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        
        # 4. 输出线性变换
        output = self.W_O(output)
        
        return output, attn


# ============================================================
# 第5层：PositionwiseFeedForward（前馈网络）
# ============================================================
class PositionwiseFFN(nn.Module):
    """两层全连接网络，先放大再缩小
    
    公式: FFN(x) = max(0, xW₁+b₁)W₂+b₂
    维度: d_model → d_ff → d_model
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ============================================================
# 第6层：Encoder 编码器
# ============================================================
class EncoderLayer(nn.Module):
    """单层编码器
    
    结构: Self-Attention → Add&Norm → FFN → Add&Norm
    """
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-Attention + 残差连接 + LayerNorm
        attn_out, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN + 残差连接 + LayerNorm
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        
        return x


class Encoder(nn.Module):
    """N层编码器堆叠
    
    输入: (B, S) 整数索引 → 输出: (B, S, d_model) 语义向量
    """
    def __init__(self, vocab_size, d_model, h, d_ff, N, max_len, dropout=0.1):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)
        ])
    
    def forward(self, x, mask=None):
        x = self.embedding(x)
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x


# ============================================================
# 第7层：Decoder 解码器
# ============================================================
class DecoderLayer(nn.Module):
    """单层解码器
    
    结构: 
      Masked Self-Attention → Add&Norm → 
      Cross-Attention → Add&Norm → 
      FFN → Add&Norm
    
    关键: Cross-Attention 的 K,V 来自 Encoder，Q 来自 Decoder
    """
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.masked_attn = MultiHeadAttention(d_model, h, dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # 1. Masked Self-Attention
        attn_out, _ = self.masked_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # 2. Cross-Attention: Q=decoder, K,V=encoder
        cross_out, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(cross_out))
        
        # 3. FFN
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        
        return x


class Decoder(nn.Module):
    """N层解码器堆叠
    
    输入: (B, S) 目标词索引 + Encoder输出
    输出: (B, S, d_model) 解码后的表示
    """
    def __init__(self, vocab_size, d_model, h, d_ff, N, max_len, dropout=0.1):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)
        ])
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.embedding(x)
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return x


# ============================================================
# 第8层：Transformer（完整模型）
# ============================================================
class Transformer(nn.Module):
    """完整的Encoder-Decoder Transformer
    
    参数:
        src_vocab_size: 源语言词汇表大小
        tgt_vocab_size: 目标语言词汇表大小
        d_model: 模型维度（默认32）
        h: 注意力头数（默认4）
        d_ff: 前馈网络隐藏层维度（默认64）
        N: Encoder/Decoder层数（默认2）
        max_len: 最大序列长度（默认50）
        dropout: Dropout比率（默认0.1）
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, 
                 d_model=32, h=4, d_ff=64, N=2, max_len=50, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.encoder = Encoder(src_vocab_size, d_model, h, d_ff, N, max_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, h, d_ff, N, max_len, dropout)
        self.projection = nn.Linear(d_model, tgt_vocab_size)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        output = self.projection(dec_output)
        return output


# ============================================================
# 数据准备
# ============================================================
PAD_IDX = 0
UNK_IDX = 1
SOS_IDX = 2
EOS_IDX = 3

def build_dataset():
    """构建中英平行语料（极小型，用于快速验证）"""
    pairs = [
        # 基础主谓宾
        ("我 爱 你", "I love you"),
        ("你 爱 我", "you love me"),
        ("我 爱 猫", "I love cat"),
        ("猫 爱 鱼", "cat love fish"),
        ("你 爱 猫", "you love cat"),
        ("我 爱 学习", "I love learning"),
        # 我是/你是 句型
        ("我 是 学生", "I am student"),
        ("你 是 老师", "you are teacher"),
        ("我 是 程序员", "I am programmer"),
        ("猫 是 可爱 的", "cat is cute"),
        ("学习 是 重要 的", "learning is important"),
        ("你 是 程序员", "you are programmer"),
        # 喜欢句型
        ("我 喜欢 你", "I like you"),
        ("你 喜欢 我", "you like me"),
        ("我 喜欢 猫", "I like cat"),
        ("你 喜欢 猫", "you like cat"),
        ("我 喜欢 学习", "I like learning"),
        ("猫 喜欢 鱼", "cat likes fish"),
        # 扩展
        ("我 有 猫", "I have cat"),
        ("你 有 鱼", "you have fish"),
    ]
    
    # 词汇表（注意特殊token的索引）
    special_tokens = {'<PAD>': PAD_IDX, '<UNK>': UNK_IDX, '<SOS>': SOS_IDX, '<EOS>': EOS_IDX}
    
    # 中文词汇
    src_words = sorted(set(w for zh, en in pairs for w in zh.split()))
    src_vocab = {**special_tokens, **{w: i+4 for i, w in enumerate(src_words)}}
    
    # 英文词汇
    tgt_words = sorted(set(w for zh, en in pairs for w in en.split()))
    tgt_vocab = {**special_tokens, **{w: i+4 for i, w in enumerate(tgt_words)}}
    
    # 构建训练数据
    def encode_sentence(sentence, vocab, add_eos=True):
        words = sentence.split()
        indices = [vocab.get(w, UNK_IDX) for w in words]
        if add_eos:
            indices.append(EOS_IDX)
        return indices
    
    data = []
    for zh, en in pairs:
        src_indices = encode_sentence(zh, src_vocab, add_eos=False)
        tgt_indices = [SOS_IDX] + encode_sentence(en, tgt_vocab, add_eos=True)
        data.append((src_indices, tgt_indices))
    
    # 划分训练/测试（小数据集就用前8条训练，后2条测试）
    train_data = data[:8]
    test_data = data[8:]
    
    return src_vocab, tgt_vocab, train_data, test_data


def collate_fn(batch, src_pad_idx=PAD_IDX, tgt_pad_idx=PAD_IDX):
    """将一批数据整理为模型输入
    
    每对 (src_indices, tgt_indices) 转换为:
    - src: (B, S_src) 
    - tgt_input: (B, S_tgt-1)  Decoder输入（去掉<EOS>）
    - tgt_output: (B, S_tgt-1)  Decoder目标（去掉<SOS>）
    """
    src_batch = [item[0] for item in batch]
    tgt_batch = [item[1] for item in batch]
    
    # 填充到相同长度
    src_lens = [len(s) for s in src_batch]
    tgt_lens = [len(t) for t in tgt_batch]
    
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)
    
    src_padded = torch.full((len(batch), max_src), src_pad_idx, dtype=torch.long)
    tgt_padded = torch.full((len(batch), max_tgt), tgt_pad_idx, dtype=torch.long)
    
    for i, (src, tgt) in enumerate(batch):
        src_padded[i, :len(src)] = torch.tensor(src, dtype=torch.long)
        tgt_padded[i, :len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    
    # Decoder输入：去掉最后一个token（<EOS>）
    tgt_input = tgt_padded[:, :-1]
    # Decoder输出：去掉第一个token（<SOS>）
    tgt_output = tgt_padded[:, 1:]
    
    return src_padded, tgt_input, tgt_output


# ============================================================
# 掩码生成
# ============================================================
def make_src_mask(src, pad_idx=PAD_IDX):
    """源序列掩码：屏蔽<PAD>位置"""
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    return src_mask  # (B, 1, 1, S)

def make_tgt_mask(tgt, pad_idx=PAD_IDX):
    """目标序列掩码：屏蔽<PAD> + 屏蔽未来位置"""
    # PAD掩码
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)
    
    # 未来位置掩码（下三角）
    seq_len = tgt.size(1)
    tgt_future_mask = torch.tril(torch.ones(seq_len, seq_len)).to(tgt.device)
    tgt_future_mask = tgt_future_mask.unsqueeze(0).unsqueeze(1)  # (1, 1, S, S)
    
    # 合并：位置既要有效（非PAD）又不能看未来
    tgt_mask = tgt_pad_mask & tgt_future_mask.bool()
    return tgt_mask  # (B, 1, S, S)


# ============================================================
# 训练函数
# ============================================================
def train_model(model, train_data, src_vocab, tgt_vocab, 
                epochs=100, lr=0.001, batch_size=16, device='cpu'):
    """训练Transformer模型"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    print(f"训练设备: {device}")
    print(f"模型参数: d_model={model.d_model}, h={4}, N={2}")
    print(f"词汇表: 中文={len(src_vocab)}, 英文={len(tgt_vocab)}")
    print(f"训练样本: {len(train_data)} 对")
    print(f"训练轮数: {epochs}")
    print("-" * 50)
    
    # 用DataLoader方便批处理
    from torch.utils.data import DataLoader, TensorDataset
    
    src_list = [torch.tensor(d[0], dtype=torch.long) for d in train_data]
    tgt_list = [torch.tensor(d[1], dtype=torch.long) for d in train_data]
    
    losses = []
    for epoch in tqdm(range(epochs), desc="训练进度"):
        model.train()
        epoch_loss = 0.0
        
        for i in range(0, len(train_data), batch_size):
            batch_data = train_data[i:i+batch_size]
            src, tgt_input, tgt_output = collate_fn(batch_data)
            
            src = src.to(device)
            tgt_input = tgt_input.to(device)
            tgt_output = tgt_output.to(device)
            
            # 生成掩码
            src_mask = make_src_mask(src)
            tgt_mask = make_tgt_mask(tgt_input)
            
            # 前向传播
            optimizer.zero_grad()
            output = model(src, tgt_input, src_mask, tgt_mask)
            
            # 计算损失 (B, S, V) → (B*S, V)  vs  (B*S,)
            loss = criterion(
                output.contiguous().view(-1, output.size(-1)),
                tgt_output.contiguous().view(-1)
            )
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / max(1, len(train_data) // batch_size + 1)
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}]  Loss: {avg_loss:.4f}")
    
    return losses


# ============================================================
# 推理函数
# ============================================================
def translate(model, sentence, src_vocab, tgt_vocab, max_len=15, device='cpu'):
    """将中文句子翻译为英文（自回归解码）"""
    model.eval()
    
    # 构建反向词汇表（索引→词）
    idx_to_tgt = {v: k for k, v in tgt_vocab.items()}
    
    words = sentence.strip().split()
    src = torch.tensor([[src_vocab.get(w, UNK_IDX) for w in words]], dtype=torch.long).to(device)
    
    with torch.no_grad():
        # 编码
        src_mask = make_src_mask(src)
        enc_output = model.encoder(src, src_mask)
        
        # 自回归解码
        tgt = torch.tensor([[SOS_IDX]], dtype=torch.long).to(device)
        
        for _ in range(max_len):
            tgt_mask = make_tgt_mask(tgt)
            dec_output = model.decoder(tgt, enc_output, src_mask, tgt_mask)
            
            # 只看最后一个时间步
            logits = model.projection(dec_output[:, -1, :])
            next_token = logits.argmax(dim=-1).item()
            
            tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)
            
            if next_token == EOS_IDX:
                break
    
    # 解码结果
    result_words = []
    for idx in tgt[0].tolist():
        if idx in (PAD_IDX, SOS_IDX, EOS_IDX):
            continue
        result_words.append(idx_to_tgt.get(idx, '<UNK>'))
    
    return ' '.join(result_words)


def interactive_translate(model, src_vocab, tgt_vocab, device='cpu'):
    """交互式翻译"""
    print("\n" + "=" * 50)
    print("交互式翻译模式（输入 'exit' 退出）")
    print("输入中文句子（词之间用空格分隔）:")
    print("示例: 我 爱 你")
    print("=" * 50)
    
    test_sentences = [
        "我 爱 猫",
        "你 是 老师",
        "我 喜欢 学习",
        "猫 爱 鱼",
    ]
    
    print("\n📋 可测试的句子:")
    for s in test_sentences:
        print(f"   {s}")
    
    while True:
        sentence = input("\n输入中文: ").strip()
        if sentence.lower() == 'exit':
            break
        if not sentence:
            continue
        
        result = translate(model, sentence, src_vocab, tgt_vocab, device=device)
        print(f"翻译结果: {result}")


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("简易Transformer - 从零构建")
    print("=" * 60)
    
    # 1. 构建数据集
    print("\n[1/5] 构建数据集...")
    src_vocab, tgt_vocab, train_data, test_data = build_dataset()
    print(f"   中文词汇: {len(src_vocab)} 个")
    print(f"   英文词汇: {len(tgt_vocab)} 个")
    print(f"   训练样本: {len(train_data)} 对")
    print(f"   测试样本: {len(test_data)} 对")
    
    # 2. 创建模型
    print("\n[2/5] 创建模型...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=32,
        h=4,
        d_ff=64,
        N=2,
        max_len=50,
        dropout=0.1
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   模型参数量: {total_params:,}")
    print(f"   运行设备: {device}")
    
    # 3. 训练模型
    print("\n[3/5] 开始训练...")
    losses = train_model(model, train_data, src_vocab, tgt_vocab, 
                         epochs=100, device=device)
    
    print(f"\n   训练完成！最终损失: {losses[-1]:.4f}")
    
    # 4. 测试
    print("\n[4/5] 测试集翻译...")
    for src_indices, tgt_indices in test_data:
        # 将索引转回句子
        idx_to_src = {v: k for k, v in src_vocab.items()}
        idx_to_tgt = {v: k for k, v in tgt_vocab.items()}
        
        src_sentence = ' '.join([idx_to_src[i] for i in src_indices])
        tgt_sentence = ' '.join([idx_to_tgt[i] for i in tgt_indices[1:-1]])  # 去掉SOS和EOS
        
        prediction = translate(model, src_sentence, src_vocab, tgt_vocab, device=device)
        print(f"  源: {src_sentence}")
        print(f"  目标: {tgt_sentence}")
        print(f"  预测: {prediction}")
        print()
    
    # 5. 交互式翻译
    print("\n[5/5] 进入交互式翻译模式")
    interactive_translate(model, src_vocab, tgt_vocab, device=device)


if __name__ == '__main__':
    main()
