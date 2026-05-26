"""
Transformer Web Demo
====================
A web-based interactive demo for visualizing Transformer translation
and attention mechanisms.

Start: python web_server.py
Then:  http://localhost:5000
"""

import os, sys, json, time, math

# 确保工作目录是脚本所在目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# ============================================================
# 1. 模型定义（直接从06-实现代码.py复制核心组件）
# ============================================================

class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
    def forward(self, x):
        return self.emb(x) * math.sqrt(self.emb.embedding_dim)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.h = h
        self.d_k = d_model // h
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.attention = ScaledDotProductAttention()
        self.dropout = nn.Dropout(dropout)
    def forward(self, Q, K, V, mask=None):
        B = Q.size(0)
        Q = self.W_Q(Q).view(B, -1, self.h, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(B, -1, self.h, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(B, -1, self.h, self.d_k).transpose(1, 2)
        output, attn = self.attention(Q, K, V, mask)
        output = output.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        output = self.W_O(output)
        return output, attn

class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, mask=None):
        attn_out, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, h, d_ff, N, max_len, dropout=0.1):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
    def forward(self, x, mask=None):
        x = self.embedding(x)
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x

class DecoderLayer(nn.Module):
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
        attn_out, _ = self.masked_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        cross_out, cross_attn = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(cross_out))
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x, cross_attn

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, h, d_ff, N, max_len, dropout=0.1):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.embedding(x)
        x = self.pe(x)
        all_attn = []
        for layer in self.layers:
            x, attn = layer(x, enc_output, src_mask, tgt_mask)
            all_attn.append(attn.detach().cpu())
        return x, all_attn

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=32, h=4, d_ff=64, N=2, max_len=50, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.encoder = Encoder(src_vocab_size, d_model, h, d_ff, N, max_len, dropout)
        self.decoder = Decoder(tgt_vocab_size, d_model, h, d_ff, N, max_len, dropout)
        self.projection = nn.Linear(d_model, tgt_vocab_size)
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output = self.encoder(src, src_mask)
        dec_output, attn_list = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        output = self.projection(dec_output)
        return output, attn_list


# ============================================================
# 2. 数据准备
# ============================================================

PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3

# 训练数据（20句，全部用于训练）
TRAINING_PAIRS = [
    ("我 爱 你", "I love you"),
    ("你 爱 我", "you love me"),
    ("我 爱 猫", "I love cat"),
    ("猫 爱 鱼", "cat love fish"),
    ("你 爱 猫", "you love cat"),
    ("我 爱 学习", "I love learning"),
    ("我 是 学生", "I am student"),
    ("你 是 老师", "you are teacher"),
    ("我 是 程序员", "I am programmer"),
    ("猫 是 可爱 的", "cat is cute"),
    ("学习 是 重要 的", "learning is important"),
    ("你 是 程序员", "you are programmer"),
    ("我 喜欢 你", "I like you"),
    ("你 喜欢 我", "you like me"),
    ("我 喜欢 猫", "I like cat"),
    ("你 喜欢 猫", "you like cat"),
    ("我 喜欢 学习", "I like learning"),
    ("猫 喜欢 鱼", "cat likes fish"),
    ("我 有 猫", "I have cat"),
    ("你 有 鱼", "you have fish"),
]

def build_vocab():
    special_tokens = {'<PAD>': PAD_IDX, '<UNK>': UNK_IDX, '<SOS>': SOS_IDX, '<EOS>': EOS_IDX}
    src_words = sorted(set(w for zh, en in TRAINING_PAIRS for w in zh.split()))
    tgt_words = sorted(set(w for zh, en in TRAINING_PAIRS for w in en.split()))
    src_vocab = {**special_tokens, **{w: i+4 for i, w in enumerate(src_words)}}
    tgt_vocab = {**special_tokens, **{w: i+4 for i, w in enumerate(tgt_words)}}
    idx_to_tgt = {v: k for k, v in tgt_vocab.items()}
    return src_vocab, tgt_vocab, idx_to_tgt

def build_data(src_vocab, tgt_vocab):
    data = []
    for zh, en in TRAINING_PAIRS:
        src = [src_vocab.get(w, UNK_IDX) for w in zh.split()]
        tgt = [SOS_IDX] + [tgt_vocab.get(w, UNK_IDX) for w in en.split()] + [EOS_IDX]
        data.append((src, tgt))
    return data

def make_src_mask(src):
    return (src != PAD_IDX).unsqueeze(1).unsqueeze(2)

def make_tgt_mask(tgt):
    tgt_pad = (tgt != PAD_IDX).unsqueeze(1).unsqueeze(2)
    seq_len = tgt.size(1)
    tgt_future = torch.tril(torch.ones(seq_len, seq_len)).to(tgt.device)
    tgt_future = tgt_future.unsqueeze(0).unsqueeze(1)
    return tgt_pad & tgt_future.bool()


# ============================================================
# 3. 训练函数
# ============================================================

def train_model(model, data, src_vocab, tgt_vocab, epochs=200, lr=0.001, device='cpu'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for src_indices, tgt_indices in data:
            src = torch.tensor([src_indices], dtype=torch.long).to(device)
            tgt = torch.tensor([tgt_indices], dtype=torch.long).to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            src_mask = make_src_mask(src)
            tgt_mask = make_tgt_mask(tgt_input)
            
            optimizer.zero_grad()
            output, _ = model(src, tgt_input, src_mask, tgt_mask)
            
            loss = criterion(output.contiguous().view(-1, output.size(-1)),
                             tgt_output.contiguous().view(-1))
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(data)
        losses.append(avg_loss)
    
    return losses


# ============================================================
# 4. 推理函数（带注意力权重返回）
# ============================================================

def translate_with_attention(model, sentence, src_vocab, idx_to_tgt, max_len=15, device='cpu'):
    model.eval()
    
    words = sentence.strip().split()
    src = torch.tensor([[src_vocab.get(w, UNK_IDX) for w in words]], dtype=torch.long).to(device)
    
    with torch.no_grad():
        src_mask = make_src_mask(src)
        enc_output = model.encoder(src, src_mask)
        
        tgt = torch.tensor([[SOS_IDX]], dtype=torch.long).to(device)
        
        for _ in range(max_len):
            tgt_mask = make_tgt_mask(tgt)
            dec_output, attn_list = model.decoder(tgt, enc_output, src_mask, tgt_mask)
            
            logits = model.projection(dec_output[:, -1, :])
            next_token = logits.argmax(dim=-1).item()
            
            tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)
            
            if next_token == EOS_IDX:
                break
    
    result_words = []
    for idx in tgt[0].tolist():
        if idx in (PAD_IDX, SOS_IDX, EOS_IDX):
            continue
        result_words.append(idx_to_tgt.get(idx, '<UNK>'))
    
    # 取出最后一层 Cross-Attention 权重可视化
    cross_attn = attn_list[-1] if attn_list else None
    attn_data = None
    src_words_list = words
    tgt_words_list = [idx_to_tgt.get(int(i), '?') for i in tgt[0].tolist() 
                      if int(i) not in (PAD_IDX, SOS_IDX, EOS_IDX)]
    
    if cross_attn is not None:
        # cross_attn shape: (B=1, h, tgt_len, src_len)
        attn_matrix = cross_attn[0].cpu().numpy()  # (h, tgt_len, src_len)
        # 平均多头
        attn_mean = attn_matrix.mean(axis=0)  # (tgt_len, src_len)
        attn_data = {
            "src_words": src_words_list,
            "tgt_words": tgt_words_list,
            "matrix": attn_mean[-len(tgt_words_list):, :len(src_words_list)].tolist()
        }
    
    return ' '.join(result_words), attn_data


# ============================================================
# 5. Flask Web 服务
# ============================================================

app = Flask(__name__)
CORS(app)

# 全局变量
model = None
src_vocab = None
idx_to_tgt = None
training_losses = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def api_status():
    """返回模型状态"""
    return jsonify({
        'model_loaded': model is not None,
        'vocab_size_src': len(src_vocab) if src_vocab else 0,
        'vocab_size_tgt': len(idx_to_tgt) if idx_to_tgt else 0,
        'training_pairs': len(TRAINING_PAIRS),
        'trained': len(training_losses) > 0
    })

@app.route('/api/train', methods=['POST'])
def api_train():
    """训练模型"""
    global model, src_vocab, idx_to_tgt, training_losses
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 构建词汇表和数据
    src_vocab, tgt_vocab, idx_to_tgt = build_vocab()
    data = build_data(src_vocab, tgt_vocab)
    
    # 创建模型
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=32, h=4, d_ff=64, N=2, max_len=50, dropout=0.1
    )
    
    # 训练
    epochs = int(request.json.get('epochs', 200)) if request.json else 200
    training_losses = train_model(model, data, src_vocab, tgt_vocab, 
                                  epochs=epochs, device=device)
    
    # 保存模型
    torch.save(model.state_dict(), 'model.pt')
    
    return jsonify({
        'success': True,
        'final_loss': round(training_losses[-1], 4),
        'epochs': epochs,
        'losses': [round(l, 4) for l in training_losses[::10]]  # 每10轮采样
    })

@app.route('/api/translate', methods=['POST'])
def api_translate():
    """翻译接口"""
    if model is None:
        return jsonify({'error': '模型未训练，请先点击"训练模型"'}), 400
    
    sentence = request.json.get('sentence', '').strip()
    if not sentence:
        return jsonify({'error': '请输入句子'}), 400
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    start = time.time()
    result, attn_data = translate_with_attention(
        model, sentence, src_vocab, idx_to_tgt, device=device
    )
    elapsed = int((time.time() - start) * 1000)
    
    # 测试一些示例句
    examples = [
        ("我 爱 你", None),
        ("我 是 学生", None),
        ("我 喜欢 猫", None),
        ("你 有 鱼", None),
        ("猫 是 可爱 的", None),
    ]
    example_results = []
    for s, _ in examples:
        r, _ = translate_with_attention(model, s, src_vocab, idx_to_tgt, device=device)
        example_results.append({"zh": s, "en": r})
    
    return jsonify({
        'result': result,
        'time_ms': elapsed,
        'attention': attn_data,
        'examples': example_results
    })

@app.route('/api/examples')
def api_examples():
    """返回预置示例句子"""
    return jsonify({
        'examples': [
            "我 爱 你", "你 爱 我", "我 爱 猫", "猫 爱 鱼",
            "我 是 学生", "你 是 老师", "我 是 程序员",
            "猫 是 可爱 的", "学习 是 重要 的",
            "我 喜欢 你", "我 喜欢 学习", "猫 喜欢 鱼",
            "我 有 猫", "你 有 鱼"
        ]
    })


# ============================================================
# 6. 启动
# ============================================================

if __name__ == '__main__':
    print("=" * 55)
    print("  Transformer Web 测试系统")
    print("=" * 55)
    
    # 自动加载已训练的模型
    if os.path.exists('model.pt'):
        print("\n📦 检测到已训练的模型 model.pt")
        src_vocab, tgt_vocab, idx_to_tgt = build_vocab()
        model = Transformer(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            d_model=32, h=4, d_ff=64, N=2, max_len=50, dropout=0.1
        )
        model.load_state_dict(torch.load('model.pt', map_location='cpu'))
        model.eval()
        training_losses = [0.1]  # 占位
        print("✅ 模型加载成功！")
    else:
        print("\n⚠️  未检测到模型文件，启动后请在页面点击【训练模型】")
    
    print(f"\n🌐 启动地址: http://localhost:5000")
    print("💡 按 Ctrl+C 停止服务\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)
