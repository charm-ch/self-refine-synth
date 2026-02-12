# Core 模块说明 (`src/core`)

`src/core` 是整个 self-refine 数据合成系统的**中枢**：负责把配置、LLM 调用、角色（Solver/Critic）以及数据落盘串成一条可重复执行的流水线。

## 文件架构

- `__init__.py`
  - 包标识文件，无业务逻辑。
- `llm_engine.py`
  - **LLM 调用封装层**：把 OpenAI Python SDK 统一封装为 `LLMEngine.chat()`，并支持 OpenAI-compatible 端点（通过 `base_url`）。
  - 提供 `LLMConfig`（LLM 配置结构）与 `expand_env_vars()`（配置中的环境变量展开）。
- `pipeline.py`
  - **核心流水线编排层**：实现 “Generate → Critique → Refine” 的循环，负责读种子、调用角色、写 JSONL 结果与日志。
  - 提供配置加载函数、`SelfRefinePipeline` 主类、以及 `ensure_example_seeds()` 示例种子生成。

## 关键组件与职责边界

### 1) `LLMEngine`（`llm_engine.py`）

**目标**：把“具体怎么调用模型”从业务逻辑中剥离出去。

- **输入**：`LLMConfig`（模型名、温度、最大 token、重试次数、可选 `base_url`）
- **输出**：`chat()` 返回模型输出文本 `str`
- **特性**：
  - **重试机制**：失败后指数退避重试，最终抛出 `RuntimeError`
  - **OpenAI-compatible**：若配置了 `base_url`，则用同一套 OpenAI SDK 请求第三方兼容服务（例如智谱 / vLLM / DeepSeek 等）
  - **鉴权**：OpenAI SDK 默认读取环境变量 `OPENAI_API_KEY`

> 为什么要单独封装？  
> 这样 `pipeline.py` 和 `roles/` 不需要关心“HTTP 怎么发、怎么重试、兼容端点怎么配”。

### 2) `SelfRefinePipeline`（`pipeline.py`）

**目标**：把整个合成过程变成一个可控、可追溯、可落盘的循环。

它负责：

- **加载配置**：`config/config.yaml` → `AppConfig`
- **加载提示词资产**：`config/prompts.yaml` → `solver_draft / solver_refine / critic_critique`
- **初始化依赖**：
  - `LLMEngine`
  - `Solver`（`src/roles/solver.py`）
  - `Critic`（`src/roles/critic.py`）
  - logger（`src/utils/logger.py`）
- **IO 路径管理**：根据 `data_dir` + 文件名生成 `seeds/drafts/critiques/final` 路径
- **执行并写入 JSONL**：
  - `data/1_drafts.jsonl`
  - `data/2_critiques.jsonl`
  - `data/3_final_dataset.jsonl`

## 工作流程（端到端）

下面是每条 seed 的数据流（省略异常处理与日志）：

1. **读取种子**：从 `data/0_seeds.jsonl` 逐行读取
   - 期望字段：`id` + `input`（或兼容 `prompt`）
2. **Generate（Solver.draft）**
   - 输入：`problem`
   - 输出：`draft_text`（原始文本）、`draft_rationale`、`draft_output`
   - 落盘：写入 `data/1_drafts.jsonl`
3. **循环 max_rounds 次：Critique → Refine**
   - **Critique（Critic.critique）**
     - 输入：`problem` + `current_text`
     - 输出：`critic_text`
     - 落盘：写入 `data/2_critiques.jsonl`
   - **Refine（Solver.refine）**
     - 输入：`problem` + `current_text` + `critic_text`
     - 输出：`refined_text/refined_rationale/refined_output`
     - 更新：作为下一轮的 `current_*`
4. **写最终数据集**
   - 输出字段：`{input, rationale, output}`（额外带 `id/ts/model/temperature/max_rounds` 元信息）
   - 落盘：写入 `data/3_final_dataset.jsonl`

### 关于“空回复保护”

某些 OpenAI-compatible 服务偶发会返回空 `content`。为避免把已有答案覆盖成空，本流水线在 refine 阶段做了保护：

- 若某轮 `critic_text` 为空：停止后续 refinement，保留当前答案
- 若某轮 refine 返回全空：跳过该轮更新，保留上一轮非空结果

## 配置加载链路

- `config/config.yaml` → `load_app_config()`
  - 通过 `expand_env_vars()` 支持 `${OPENAI_BASE_URL}` 这类环境变量引用
- `config/prompts.yaml` → `load_prompts()`

建议实践：

- **API Key**：用环境变量 `OPENAI_API_KEY`（放到 `.env` 或系统环境变量）
- **兼容端点**：用 `OPENAI_BASE_URL` 或者直接在 `config.yaml` 写死 `base_url`

## 如何扩展

- **换模型/供应商**：改 `config/config.yaml` 的 `model/base_url/temperature` 即可
- **新增角色**：在 `src/roles/` 增加角色类，`pipeline.py` 中编排调用顺序
- **新增评估**：可在 `pipeline.run()` 结束后新增一步 “Judge/Eval”，并把结果写入 `data/4_eval.jsonl`

