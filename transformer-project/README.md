# Transformer Interactive Web Demo 🤖

An interactive web application for visualizing how Transformer models perform machine translation and how attention mechanisms work internally.

## 🔗 Live Pages

- [Transformer Visual Guide](https://johnny0918.github.io/transformer_visual/) — visual explanation of 8 core Transformer components
- [Attention Comparison](https://johnny0918.github.io/transformer_visual/attention_comparison.html) — compare Self-Attention vs Cross-Attention vs Masked-Attention

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip (Python package manager)

### Setup

```bash
# Clone the repo
git clone https://github.com/johnny0918/transformer_visual.git
cd transformer_visual/transformer-project

# Install dependencies
pip install -r requirements.txt

# Start the web server
python web_server.py
```

### Usage

1. Open your browser and visit **http://localhost:5000**
2. Click **"Train"** — wait ~5-10 seconds for training
3. Type a Chinese sentence (e.g. `我 爱 你`) and click **"Translate"**
4. Watch the **Attention Heatmap** — see which English words focus on which Chinese words
5. Try the example chips or the **Batch Test** button

### Model Details

| Parameter | Value | Description |
|-----------|-------|-------------|
| d_model | 32 | Embedding dimension |
| h | 4 | Attention heads |
| d_ff | 64 | Feed-forward hidden size |
| N | 2 | Encoder/Decoder layers |
| Params | 43,763 | Total parameters |
| Training data | 20 sentence pairs | Chinese→English |

A pre-trained model (`model.pt`) is included — no need to train unless you want to customize data.

## 📁 Project Structure

```
transformer_visual/
├── index.html                      # Transformer Visual Guide (GitHub Pages)
├── attention_comparison.html       # Attention Comparison (GitHub Pages)
│
└── transformer-project/            # Interactive Web Demo
    ├── web_server.py               # Flask backend (model + training + API)
    ├── requirements.txt            # Python dependencies
    ├── model.pt                    # Pre-trained weights (~200KB)
    ├── templates/
    │   └── index.html              # Web frontend (dark theme UI)
    ├── README.md                   # This file (English)
    ├── README-zh.md                # Chinese documentation
    │
    # Educational documents (Chinese):
    ├── 01-规划文档.md               # Project planning
    ├── 02-架构设计.md               # Architecture design
    ├── 03-技术栈说明.md              # Tech stack explanation
    ├── 04-堆叠思路.md               # Layer-by-layer construction
    ├── 05-测试文档.md               # Testing documentation
    ├── 06-实现代码.py               # Standalone training script (639 lines)
    └── 07-运行指引.md               # Running guide
```

## 🔬 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/status` | GET | Model status (trained/untrained) |
| `/api/train` | POST | Train model (body: `{epochs: 200}`) |
| `/api/translate` | POST | Translate (body: `{sentence: "我 爱 你"}`) |
| `/api/examples` | GET | List example sentences |

## 🌐 Access from Other Devices

Once the server is running on your machine, other devices on the same local network can access it:

1. Find your local IP: `ipconfig` (Windows) or `ifconfig` (Linux/Mac)
2. Visit `http://YOUR_IP:5000` from other devices
3. Make sure firewall allows port 5000

## 📝 License

MIT — free to use, modify, and share.
