# self-refine-synth

Agentic 数据合成：使用 **Solver → Critic → Refine** 的自我反思循环，把种子题目自动合成为 `{input, rationale, output}` 数据集，并保留中间过程（draft/critic 记录）便于追溯。

## 目录结构

- `config/config.yaml`: 全局配置（模型、温度、最大轮次/重试、输出文件名等）
- `config/prompts.yaml`: Solver/Critic 提示词资产
- `data/0_seeds.jsonl`: 种子题
- `data/1_drafts.jsonl`: Solver 初稿
- `data/2_critiques.jsonl`: Critic 评价
- `data/3_final_dataset.jsonl`: 最终数据集（训练用）

## 安装

```bash
cd self-refine-synth
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

创建 `.env`（或直接设置环境变量）：

- `OPENAI_API_KEY`: 必填
- `OPENAI_BASE_URL`: 可选（OpenAI-compatible 服务端点，如 vLLM/DeepSeek 等）

### 使用智谱（Zhipu/BigModel）

本项目走的是 **OpenAI SDK + OpenAI-compatible base_url** 路线，因此调用智谱时也使用同一套环境变量命名：

- `OPENAI_API_KEY`：填写你的智谱 API Key
- `OPENAI_BASE_URL`：填写智谱提供的 **OpenAI 兼容** Base URL（通常以 `/v1` 结尾）

然后在 `config/config.yaml` 里把 `model` 改成你要用的智谱模型（例如 `glm-4-plus` / `glm-4` 等）。

## 运行

初始化示例种子（如果 `data/0_seeds.jsonl` 不存在会自动创建；也可手动创建）：

```bash
python main.py --init-seeds
```

开始合成（默认处理全部 seeds）：

```bash
python main.py
```

仅处理前 N 条：

```bash
python main.py --limit 10
```

## seeds 格式

`data/0_seeds.jsonl` 每行一个 JSON：

```json
{"id":"any-unique-id","input":"your problem statement"}
```

也兼容 `prompt` 字段（优先 `input`）。

