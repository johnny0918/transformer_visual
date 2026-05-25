# Transformer 从零学习 · 使用与操作手册

> 版本: 1.0  
> 适用对象: 大模型零基础学习者  
> 适用平台: Windows 10 (PowerShell)  
> Python 环境: Anaconda (myenv)

---

## 第一部分：项目总览

### 1.1 你拥有什么

本项目包含三大产出，构成一个完整的学习闭环：

```
📂 transformer-project/          ← 核心项目（可运行、可修改）
📄 transformer_visual_guide.html ← 图解教材（8大知识点可视化）
📄 attention_comparison.html     ← 对比实验（3种注意力机制对比）
```

#### 三大产出的关系

```
图解教材 ──→ 理解理论（8大模块）
   │
   ▼
对比实验 ──→ 理解差异（Self vs Cross vs Masked）
   │
   ▼
项目代码 ──→ 动手实践（训练 + 翻译 + Web测试）
```

### 1.2 文件清单

| 文件 | 位置 | 类型 | 用途 |
|------|------|------|------|
| `01-规划文档.md` | `transformer-project/` | 文档 | 项目规划、路线图 |
| `02-架构设计.md` | `transformer-project/` | 文档 | 架构图、数据流 |
| `03-技术栈说明.md` | `transformer-project/` | 文档 | 每个模块原理解释 |
| `04-堆叠思路.md` | `transformer-project/` | 文档 | 逐层构建代码指南 |
| `05-测试文档.md` | `transformer-project/` | 文档 | 单元测试校验代码 |
| `06-实现代码.py` | `transformer-project/` | Python | 完整模型代码（639行） |
| `07-运行指引.md` | `transformer-project/` | 文档 | 运行、调试、下一步 |
| `web_server.py` | `transformer-project/` | Python | Web 测试服务后端 |
| `templates/index.html` | `transformer-project/` | HTML | Web 测试前端页面 |
| `model.pt` | `transformer-project/` | 权重 | 预训练模型（自动生成） |
| `transformer_visual_guide.html` | `project/` | HTML | 8大模块图解 |
| `attention_comparison.html` | `project/` | HTML | 注意力机制对比 |

---

## 第二部分：快速启动

### 2.1 环境要求

```
操作系统: Windows 10
Python: 3.11 (Anaconda myenv)  ← 已配置
依赖: torch, numpy, tqdm, flask, flask-cors  ← 已安装
```

### 2.2 方式一：命令行训练 + 翻译

这是最简单的方式，直接在终端里运行模型。

**操作步骤：**

1. 打开 **PowerShell**
2. 逐条执行：

```powershell
cd D:\HermesAgent\hermes-agent\project\transformer-project
D:\App\Anaconda\envs\myenv\python.exe 06-实现代码.py
```

3. 等待训练完成（约 2-5 秒）
4. 进入交互翻译模式，输入中文句子：

```
输入中文: 我 爱 你
翻译结果: I love you

输入中文: 猫 爱 鱼
翻译结果: cat love fish

输入中文: exit
退出
```

**预期输出：**
```
============================================================
简易Transformer - 从零构建
============================================================

[1/5] 构建数据集...
   中文词汇: 17 个
   英文词汇: 19 个
   训练样本: 20 对
   
[2/5] 创建模型...
   模型参数量: 43,763
   
[3/5] 开始训练...
Epoch [100/100]  Loss: 0.0473
   
[4/5] 测试集翻译...
  源: 我 喜欢 学习 → 预测: I like learning ✅
```

### 2.3 方式二：Web 浏览器测试

推荐方式，交互更友好，有注意力可视化。

**操作步骤：**

1. 打开 **PowerShell**
2. 逐条执行：

```powershell
cd D:\HermesAgent\hermes-agent\project\transformer-project
D:\App\Anaconda\envs\myenv\python.exe web_server.py
```

3. 看到以下输出表示启动成功：

```
=======================================================
  Transformer Web 测试系统
=======================================================

📦 检测到已训练的模型 model.pt
✅ 模型加载成功！

🌐 启动地址: http://localhost:5000
💡 按 Ctrl+C 停止服务
```

4. 打开浏览器，访问 **http://localhost:5000**
5. 页面操作流程：

```
① 点击【开始训练】 → 等待 5-10 秒
② 观察损失曲线下降
③ 在输入框输入 "我 爱 你" → 点【翻译】
④ 查看注意力热力图（每个英文词对中文词的关注强度）
⑤ 点击示例句子芯片一键翻译
⑥ 点击【批量测试】查看所有句子效果
```

6. 使用完毕，在 PowerShell 中按 **`Ctrl+C`** 停止服务

### 2.4 方式三：浏览器打开图解页面

不需要启动任何服务，直接用浏览器打开 HTML 文件：

```
文件1: D:\HermesAgent\hermes-agent\project\transformer_visual_guide.html
文件2: D:\HermesAgent\hermes-agent\project\attention_comparison.html
```

**快速打开方法：**
- 在文件资源管理器中找到文件，双击
- 或在 PowerShell 中：`start D:\...\transformer_visual_guide.html`

---

## 第三部分：界面功能详解

### 3.1 Web 页面布局

```
┌─────────────────────────────────────────────┐
│  🔝 顶部状态栏                               │
│  ● 已训练 | 参数: 43,763 | 数据: 20 句       │
├─────────────────────────────────────────────┤
│  🏋️ 训练面板                                 │
│  [开始训练]  训练完成！最终损失: 0.0473       │
│  ┌─ 损失曲线 ──────────────────────────┐    │
│  │  ╱╲      (训练轮次 vs 损失值)       │    │
│  │ ╱  ╲╱╲___________________           │    │
│  └─────────────────────────────────────┘    │
├─────────────────────────────────────────────┤
│  🌐 翻译面板                                 │
│  ┌─────────────────────┐ [翻 译]            │
│  │ 我 爱 你            │                    │
│  └─────────────────────┘                    │
│  [我 爱 你] [猫 爱 鱼] [我 是 学生] ...      │
│                                             │
│  ┌─ 翻译结果 ─────────────────────────┐    │
│  │  翻译结果                           │    │
│  │  I love you                         │    │
│  │  推理耗时: 24ms                      │    │
│  └─────────────────────────────────────┘    │
├─────────────────────────────────────────────┤
│  🔍 注意力热力图                             │
│  ┌─ 英文词 → 中文词 注意力矩阵 ───────┐    │
│  │     我    爱    你                  │    │
│  │  I  0.03  0.94  0.03               │    │
│  │ love 0.15  0.04  0.81              │    │
│  │ you 0.43  0.37  0.20               │    │
│  │ 弱 ━━━━━━━━━━━━━━━━━━━━━━━ 强     │    │
│  └─────────────────────────────────────┘    │
├─────────────────────────────────────────────┤
│  📋 批量测试                                 │
│  ┌─ 所有句子翻译结果 ─────────────────┐    │
│  │ 我 爱 你    → I love you          │    │
│  │ 我 是 学生  → I am student        │    │
│  │ 猫 喜欢 鱼  → cat likes fish      │    │
│  └─────────────────────────────────────┘    │
└─────────────────────────────────────────────┘
```

### 3.2 注意力热力图解读

注意力矩阵是理解 Transformer 内部工作的**最直观窗口**。

**读图方法（以 "我 爱 你" → "I love you" 为例）：**

```
        我     爱     你       ← 中文词（源序列）
      ┌─────────────────┐
  I   │ 0.03 │ 0.94 │ 0.03│   ← "I" 最关注 "爱"
      ├─────┼─────┼─────┤
 love │ 0.15 │ 0.04 │ 0.81│   ← "love" 最关注 "你"
      ├─────┼─────┼─────┤
 you  │ 0.43 │ 0.37 │ 0.20│   ← "you" 在各词间分散
      └─────────────────┘
```

**数值含义：**
- 0.00~0.10 → 几乎不关注（灰色）
- 0.10~0.30 → 少量关注（淡紫）
- 0.30~0.60 → 中等关注（紫色）
- 0.60~1.00 → 高度关注（亮绿）

**为什么注意力分布不是完美的？**
- 模型只有 43,763 个参数，d_model=32，表示能力有限
- 训练数据只有 20 句，没有大规模语料支撑
- **这正是学习的目的：看到小模型的局限，理解大模型为什么需要海量参数和数据**

### 3.3 损失曲线解读

```
损失值
3.0 ┤ ╲
2.5 ┤  ╲
2.0 ┤   ╲
1.5 ┤    ╲
1.0 ┤     ╲╲
0.5 ┤       ╲╲___
0.0 ┤─────────────
    0    50    100   训练轮次
```

**正常曲线特征：**
- 起始 ~3.0：随机猜 22 个词的理论损失（ln 22 ≈ 3.09）
- 快速下降 0-20 轮：模型在学习基本模式
- 缓慢下降 20-100 轮：精细调整
- 最终 ~0.05：几乎完美记住训练数据

**异常曲线诊断：**

| 现象 | 原因 | 解决 |
|------|------|------|
| 损失在 3.0 不降 | 学习率太大/太小 | 调 lr 到 0.0005-0.01 |
| 损失为 NaN | 梯度爆炸 | 加梯度裁剪 |
| 损失突然上升 | 学习率过大震 | 降低 lr |
| 损失降到 0 但翻译不准 | 过拟合，数据太少 | 加更多数据 |

---

## 第四部分：模型修改指南

### 4.1 修改训练数据

打开 `06-实现代码.py`，找到 `build_dataset()` 函数，在 `pairs` 列表中添加或修改句子：

```python
def build_dataset():
    pairs = [
        ("我 爱 你", "I love you"),
        # 在这里添加新句子，格式：
        ("我 吃 苹果", "I eat apple"),     # ← 新增
        ("你 喝 水", "you drink water"),   # ← 新增
    ]
```

**注意规则：**
1. 中文词之间用**空格**分隔
2. 英文词之间用**空格**分隔
3. 中文和英文的顺序要对应
4. 词汇表会自动构建，不需要手动维护
5. 增加数据后需要**重新训练**才能生效

### 4.2 修改模型大小

在 `06-实现代码.py` 的 `main()` 函数中：

```python
model = Transformer(
    src_vocab_size=len(src_vocab),
    tgt_vocab_size=len(tgt_vocab),
    d_model=32,    # ← 增大到 64 或 128 提升能力
    h=4,           # ← 保持 d_model % h == 0
    d_ff=64,       # ← 通常为 d_model * 2
    N=2,           # ← 增大到 3 或 4 加深网络
    max_len=50,
    dropout=0.1
)
```

**参数调整指南：**

| 参数 | 默认 | 效果 | 增大代价 |
|------|------|------|----------|
| d_model | 32 | 向量维度，表示能力 | 参数↑，训练变慢 |
| h | 4 | 注意力头数 | 需 d_model%h==0 |
| d_ff | 64 | FFN隐藏层 | 参数↑ |
| N | 2 | 层数 | 训练变深，可能梯度问题 |
| epochs | 100 | 训练轮数 | 时间↑ |
| lr | 0.001 | 学习率 | 不稳定 |

### 4.3 修改训练超参数

在 `train_model()` 调用处：

```python
losses = train_model(
    model, data, src_vocab, tgt_vocab,
    epochs=200,     # 训练轮数
    lr=0.001,       # 学习率
    device=device
)
```

---

## 第五部分：常见问题

### Q1: 翻译结果完全不对

**现象：** "我 爱 你" → "cat loves fish"

**原因：** 
- 数据太少，模型没学到足够的映射关系
- 测试句子中包含训练集没出现过的词

**解决：**
- 增加训练数据，确保测试句子中的词在训练集中出现过
- 训练更多轮次

### Q2: 输出全是 `<UNK>`

**原因：** 句子中有词汇表里不存在的词

**解决：** 检查词汇表是否包含该词。在 `build_dataset()` 中添加包含该词的句子

### Q3: Web 页面打不开

**原因：** 服务未启动或端口被占用

**解决：**

```powershell
# 检查服务是否运行
netstat -ano | findstr :5000

# 如果有输出，先杀掉占用进程
# 然后重新启动
D:\App\Anaconda\envs\myenv\python.exe web_server.py
```

### Q4: 训练时 CUDA 相关错误

**原因：** 当前环境没有 GPU

**解决：** 不用管，代码自动检测，没有 GPU 会自动用 CPU。我们的模型小，CPU 训练也很快。

### Q5: 如何从头开始重新训练

**解决：** 删除 `model.pt` 文件，然后重新启动：

```powershell
rm model.pt
D:\App\Anaconda\envs\myenv\python.exe web_server.py
```

然后在页面上点击【开始训练】。

---

## 第六部分：学习路线建议

如果你是零基础，建议按以下顺序学习：

```
第1天：打开 transformer_visual_guide.html 阅读 8 大模块
       ↓ 理解每个组件的作用
第2天：打开 attention_comparison.html 对比三种注意力
       ↓ 理解 Self/Cross/Masked 的区别
第3天：阅读 03-技术栈说明.md
       ↓ 逐概念理解 Embedding/Attention/FFN/LayerNorm
第4天：阅读 04-堆叠思路.md + 对照 06-实现代码.py
       ↓ 理解每层代码怎么写的
第5天：运行 web 服务，动手测试
       ↓ 输入自己的句子，观察注意力矩阵
第6天：修改数据，添加自己的句子
       ↓ 观察模型在新数据上的表现
第7天：修改模型参数（d_model/h/N）
       ↓ 观察参数变化对效果的影响
```

---

## 第七部分：技术词汇速查表

| 术语 | 中文 | 通俗理解 |
|------|------|----------|
| Embedding | 词嵌入 | 给每个词分配一个"身份证号码向量" |
| Positional Encoding | 位置编码 | 给每个词贴上"位置标签" |
| Self-Attention | 自注意力 | 每个词关注句子中其他所有词 |
| Multi-Head Attention | 多头注意力 | 多个角度同时做注意力 |
| Cross-Attention | 交叉注意力 | 解码器查看编码器输出的注意力 |
| Masked Attention | 掩码注意力 | 生成时不让看未来的词 |
| Residual Connection | 残差连接 | 输入直接加到输出上，防止梯度消失 |
| Layer Normalization | 层归一化 | 保持每层输出数值稳定 |
| Feed Forward Network | 前馈网络 | 两层全连接做信息变换 |
| Softmax | 归一化指数函数 | 把一堆数变成加起来等于1的概率 |
| Cross Entropy Loss | 交叉熵损失 | 衡量预测和正确答案的差距 |
| Adam | 自适应优化器 | 自动调学习率的梯度下降方法 |
| d_model | 模型维度 | 向量的大小，决定模型容量 |
| Vocabulary | 词汇表 | 模型认识的所有词的集合 |
| Token | 词元 | 模型处理的最小单位（这里就是词） |
| Epoch | 训练轮次 | 模型看完一遍所有数据 |
| Batch | 批次 | 一次同时处理多个样本 |
| Inference | 推理 | 训练好的模型做预测 |
| Overfitting | 过拟合 | 模型死记硬背训练数据，不会泛化 |

---

## 附录：快速命令速查

```powershell
# ─── 打开图解页面 ───
start D:\HermesAgent\hermes-agent\project\transformer_visual_guide.html

# ─── 打开注意力对比页面 ───
start D:\HermesAgent\hermes-agent\project\attention_comparison.html

# ─── 命令行训练+翻译 ───
cd D:\HermesAgent\hermes-agent\project\transformer-project
D:\App\Anaconda\envs\myenv\python.exe 06-实现代码.py

# ─── 启动 Web 服务 ───
cd D:\HermesAgent\hermes-agent\project\transformer-project
D:\App\Anaconda\envs\myenv\python.exe web_server.py
# 浏览器打开 http://localhost:5000

# ─── 删除保存的模型，重新训练 ───
cd D:\HermesAgent\hermes-agent\project\transformer-project
del model.pt
D:\App\Anaconda\envs\myenv\python.exe web_server.py

# ─── 查看 Python 版本 ───
D:\App\Anaconda\envs\myenv\python.exe --version

# ─── 查看看已安装的包 ───
D:\App\Anaconda\envs\myenv\pip.exe list

# ─── 安装新依赖 ───
D:\App\Anaconda\envs\myenv\pip.exe install 包名
```
