# Transformer 交互式 Web 演示 🤖

一个交互式 Web 应用，可视化 Transformer 模型如何进行机器翻译，以及注意力机制在内部是如何工作的。

## 🔗 在线图解页面

- [Transformer 图解指南](https://johnny0918.github.io/transformer_visual/) — 8 大核心模块可视化
- [注意力机制对比](https://johnny0918.github.io/transformer_visual/attention_comparison.html) — Self vs Cross vs Masked 对比

## 🚀 快速上手

### 环境要求

- Python 3.8+
- pip（Python 包管理器）

### 安装与运行

```bash
# 克隆仓库
git clone https://github.com/johnny0918/transformer_visual.git
cd transformer_visual/transformer-project

# 安装依赖
pip install -r requirements.txt

# 启动 Web 服务
python web_server.py
```

### 使用流程

1. 打开浏览器访问 **http://localhost:5000**
2. 点击 **"开始训练"** — 等待 5~10 秒
3. 输入中文句子（如 `我 爱 你`），点击 **"翻译"**
4. 查看 **注意力热力图** — 直观看到每个英文词对中文词关注强度
5. 点击示例句子芯片一键翻译
6. 点击 **"批量测试"** 查看所有句子效果

### 模型参数

| 参数 | 值 | 说明 |
|------|-----|------|
| d_model | 32 | 向量维度 |
| h | 4 | 注意力头数 |
| d_ff | 64 | 前馈网络隐层 |
| N | 2 | 编码器/解码器层数 |
| 参数量 | 43,763 | 总参数量 |
| 训练数据 | 20 句 | 中→英翻译对 |

项目已包含预训练模型 `model.pt`（~200KB），clone 下来即可直接使用，无需等待训练。

## 📁 项目结构

```
transformer_visual/
├── index.html                      # Transformer 图解指南（GitHub Pages）
├── attention_comparison.html       # 注意力对比页面（GitHub Pages）
│
└── transformer-project/            # 交互式 Web 演示
    ├── web_server.py               # Flask 后端（模型+训练+API）
    ├── requirements.txt            # Python 依赖
    ├── model.pt                    # 预训练权重（~200KB）
    ├── templates/
    │   └── index.html              # Web 前端（深色主题）
    ├── README.md                   # 英文说明
    ├── README-zh.md                # 本文件（中文说明）
    │
    # 中文学习文档：
    ├── 01-规划文档.md               # 项目规划
    ├── 02-架构设计.md               # 架构设计
    ├── 03-技术栈说明.md              # 每个模块原理解释
    ├── 04-堆叠思路.md               # 逐层构建代码指南
    ├── 05-测试文档.md               # 单元测试校验
    ├── 06-实现代码.py               # 完整模型代码（639行）
    └── 07-运行指引.md               # 运行调试指南
```

## 🌐 其他设备访问

服务器启动后，同一局域网下的其他设备可以访问：

1. **Windows**：运行 `ipconfig` 查看本机 IP（如 `192.168.1.100`）
2. 其他设备浏览器访问 `http://你的IP:5000`
3. 确保防火墙允许端口 5000（Windows 通常会弹出提示）

## 🔬 API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 页面 |
| `/api/status` | GET | 模型状态查询 |
| `/api/train` | POST | 训练模型（参数：`{epochs: 200}`） |
| `/api/translate` | POST | 翻译（参数：`{sentence: "我 爱 你"}`） |
| `/api/examples` | GET | 获取示例句子列表 |

## 📝 许可证

MIT — 自由使用、修改和分享。
