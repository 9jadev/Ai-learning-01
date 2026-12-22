# AI Learning 01 🧠

**AI Learning 01** is my hands-on learning journey into **AI engineering**, from calling an LLM API for the first time to orchestrating multiple AI agents that delegate work to each other.

Each Python file in this repo is a small, runnable project that taught me one core concept. They're ordered below roughly in the order I learned them, and each one builds on the ideas before it.

```
Raw LLM API ─► Local NLP models ─► Embeddings ─► RAG ─► Structured output ─► Prompt templates
     ─► Single agent + tools ─► Persistent memory ─► LangGraph ─► Workflows ─► Multi-agent
```

---

## Table of contents

1. [Tech stack](#tech-stack)
2. [What I learned, project by project](#what-i-learned-project-by-project)
   1. [Chatbot from scratch: system prompts, memory, streaming, tokens & cost](#1-chatbot-from-scratch--chat_botpy)
   2. [Sentiment analysis with a local model](#2-sentiment-analysis--sentiment_analysispy)
   3. [Embeddings & semantic search](#3-embeddings--semantic-search--embeddingpy)
   4. [RAG: chat with a PDF](#4-rag-retrieval-augmented-generation--ragpy)
   5. [Data validation with Pydantic](#5-data-validation-with-pydantic--pydantic_validationpy)
   6. [Prompt templates & structured output](#6-prompt-templates--structured-output--prompt_templatepy)
   7. [Single-agent orchestration: tool calling](#7-single-agent-orchestration-tool-calling--agentpy)
   8. [Persistent memory with Postgres checkpointers](#8-persistent-agent-memory--checkpointerspy)
   9. [LangGraph fundamentals](#9-langgraph-fundamentals--graphpy)
   10. [Agentic workflow: write → review → revise loop with web search](#10-agentic-workflow-write--review--revise--graphy1py)
   11. [Multi-agent orchestration: supervisor + experts](#11-multi-agent-orchestration--multi_agentpy)
3. [Running the projects](#running-the-projects)
4. [Lessons from debugging](#lessons-from-debugging)
5. [Key concepts glossary](#key-concepts-glossary)

---

## Tech stack

| Area | Tools |
|---|---|
| LLM provider | [Groq](https://groq.com) (fast inference) running `openai/gpt-oss-20b` and `openai/gpt-oss-120b` |
| LLM SDKs | `openai` Python SDK (pointed at Groq's OpenAI-compatible API), `langchain-groq` |
| Frameworks | LangChain, LangGraph |
| Local models | Hugging Face `transformers`, `sentence-transformers` (`all-MiniLM-L6-v2`, `distilbert-base-uncased-mnli`) |
| Vector database | Chroma (`langchain-chroma`) |
| Agent memory | PostgreSQL via `langgraph-checkpoint-postgres` |
| Web search tool | Tavily (`langchain-tavily`) |
| Utilities | `pydantic`, `tiktoken`, `pypdf`, `python-dotenv` |
| Environment | Python 3.14, Pipenv |

---

## What I learned, project by project

### 1. Chatbot from scratch: [`chat_bot.py`](chat_bot.py)

A terminal chatbot that plays a **nonpartisan political analyst**, built directly on the raw chat completions API with no framework. This is where I learned how LLM chat apps really work under the hood.

**Concepts:**

- **OpenAI-compatible APIs.** Groq speaks the same API as OpenAI, so the official `openai` SDK works by just changing `base_url`. The same trick works with many providers.
- **System prompts.** A `system` message placed first in the conversation sets the model's persona, tone and rules for the whole chat.
- **Chat memory.** LLMs are *stateless*: they remember nothing between calls. "Memory" means re-sending the full message history (`system` → `user` → `assistant` → …) on every request.
- **Streaming.** With `stream=True`, the reply arrives in small chunks as it's generated. I print each chunk with `flush=True` so the answer "types out" live, then join the chunks to save the full reply to memory.
- **Token counting and cost tracking.**
  - `tiktoken` counts the tokens in the user's input *before* sending it, and the bot rejects inputs that are too long.
  - The API's `usage` field reports real prompt/completion tokens. With streaming, it only arrives on the final chunk when you pass `stream_options={'include_usage': True}`.
  - Running totals give the session's cost: `(input × price + output × price) / 1,000,000`.
  - A session token budget stops the chat once it's used up.
- **Managing context-window growth.** Two strategies:
  - **Trimming** (`trim_mesage`): keep only the last *N* messages. It's simple, but older context is lost.
  - **Summarization** (`summarize_message`): once history passes a threshold, a second LLM call compresses older messages into a summary, and the recent messages are kept word for word. Each new summary includes the previous one, and I keep an *even* number of recent messages so a question is never separated from its answer.

```mermaid
flowchart LR
    U[User input] --> T{tiktoken:<br/>too long?}
    T -- yes --> R[Reject]
    T -- no --> M[Append to messages]
    M --> API[Groq API<br/>stream=True]
    API --> S[Print chunks live]
    S --> SAVE[Save full reply<br/>to memory]
    SAVE --> SUM{History > 10?}
    SUM -- yes --> C[Summarize old messages<br/>keep last 4]
    SUM -- no --> U
    C --> U
```

---

### 2. Sentiment analysis: [`sentiment_analysis.py`](sentiment_analysis.py)

Classifies text as **positive / negative / neutral** using a model that runs **locally on my machine**, with no API calls.

**Concepts:**

- **Hugging Face `pipeline`.** A one-line way to run pre-trained models for common tasks.
- **Zero-shot classification.** The `distilbert-base-uncased-mnli` model was never trained on sentiment specifically. It uses *natural language inference* to score how well the text matches each candidate label I give it (`['positive', 'negative', 'neutral']`). That means I can change the labels without retraining anything.
- **Two ways to do the same task.** Before this version I did sentiment with an LLM: a system prompt plus a **few-shot** example conversation (still visible in the `messages` list) and a strict output format. The comparison taught me the trade-offs:

| | LLM (few-shot prompt) | Local zero-shot model |
|---|---|---|
| Cost | Pay per token | Free after download |
| Speed | Network round trip | Fast and offline |
| Flexibility | Can explain its reasoning, handle sarcasm | Scores only |
| Output | Text you must parse | Ready-made labels + probabilities |

---

### 3. Embeddings & semantic search: [`embedding.py`](embedding.py)

Finds the sentence in a list whose **meaning** is closest to a query, even when they share no words.

**Concepts:**

- **Embeddings.** A model (`all-MiniLM-L6-v2`) turns text into a vector of 384 numbers. Texts with similar meanings end up close together in that vector space.
- **Cosine similarity.** Measures the angle between two vectors: 1 means identical meaning, 0 means unrelated. I implemented the search twice:
  - **Manually** (`find_closest`): loop through every vector, compute `cos_sim`, and track the best one.
  - **With the library**: `util.semantic_search(..., top_k=2)` returns the top matches, as a list of results for each query.

```
Query: "I love cats"
  cats love me          (score 0.851)   ← different word order, same meaning
  That is a happy dog   (score 0.332)
```

This is the foundation that RAG builds on.

---

### 4. RAG (Retrieval-Augmented Generation): [`rag.py`](rag.py)

A **medical Q&A assistant** that answers questions using *only* the content of a PDF (`symptoms.pdf`), with citations.

**Concepts, as a full RAG pipeline:**

1. **Load.** `pypdf` extracts the text of each page into a LangChain `Document`, with metadata (`source`, `page`).
2. **Chunk.** `RecursiveCharacterTextSplitter.from_tiktoken_encoder` splits the pages into ~110-token chunks with 10 tokens of overlap, so ideas that cross a chunk boundary aren't lost.
3. **Embed & store.** `HuggingFaceEmbeddings` with normalized vectors goes into a **Chroma vector database** that persists to disk (`./chroma`) and uses cosine distance.
4. **Avoid duplicates.** Each chunk's ID is an MD5 hash of its content, so re-running the script doesn't store the same chunk twice.
5. **Retrieve.** `similarity_search_with_score(query, k=3)` returns the 3 most relevant chunks.
6. **Generate with grounding.** The chunks are inserted into a strict system prompt:
   - Answer *only* from the provided sources, with no outside knowledge.
   - Cite sources with `[Source N]`.
   - Say "I don't have enough information" instead of guessing.
   - Point out when sources contradict each other.

```mermaid
flowchart LR
    PDF[symptoms.pdf] --> L[Load pages] --> C[Chunk<br/>110 tokens] --> E[Embed<br/>MiniLM] --> DB[(Chroma)]
    Q[Question] --> QE[Embed query] --> DB
    DB -- top 3 chunks --> P[Grounded prompt<br/>+ citations rules]
    Q --> P
    P --> LLM[Groq LLM] --> A[Answer with Source N]
```

**Why RAG matters:** it lets an LLM answer from private or up-to-date documents and greatly reduces hallucination, because every claim can be traced back to a source.

---

### 5. Data validation with Pydantic: [`pydantic_validation.py`](pydantic_validation.py)

**Concepts:**

- **`BaseModel`.** Define the shape of your data with Python type hints.
- **Type coercion.** The string `'25'` is automatically converted to the integer `25`.
- **Constraints.** `Field(ge=18, le=30)` sets the allowed range. Invalid data raises a clear `ValidationError` instead of failing silently later.
- **Descriptions and examples.** `Field(description=...)` documents each field. This matters for the next project, where those descriptions are sent to the LLM.

---

### 6. Prompt templates & structured output: [`prompt_template.py`](prompt_template.py)

Extracts a typed `User` object (name, age, companies, net worth) from a paragraph of unstructured text.

**Concepts:**

- **Prompt templates.** `ChatPromptTemplate.from_messages([...])` defines a reusable prompt with fixed system instructions and a `{text}` placeholder that's filled in on each call. Prompts become reusable components instead of hand-built strings.
- **LCEL chains.** `prompt | structured_llm` uses the pipe operator to feed the template's output straight into the model.
- **Structured output.** `llm.with_structured_output(User, method='json_schema')` turns the Pydantic model into a JSON schema the LLM must follow, and returns a validated `User` object instead of free text. There's no fragile parsing of the reply.

```
name='Elon Reeve Musk' age=55 companies=['Tesla', 'SpaceX'] net_worth='US$864 billion'
```

---

### 7. Single-agent orchestration (tool calling): [`agent.py`](agent.py)

An **AI agent** that decides by itself when to call tools: a weather function and live web search.

**Concepts:**

- **Agents vs. chains.** In a chain, *I* decide the steps. In an agent, the **LLM decides** which tool to call (if any), reads the result, and decides what to do next.
- **Tools are just Python functions.** The function's **docstring and type hints** become the tool description the LLM reads, so writing a clear docstring is effectively prompt engineering.
- **`create_agent`.** LangChain's prebuilt agent runs the loop for me: the model asks for a tool, the tool runs, the result goes back to the model, and this repeats until it gives a final answer.
- **Web search with Tavily.** `TavilySearch` gives the agent access to current information beyond its training data.
- **Message types.** `SystemMessage`, `HumanMessage` and `AIMessage` are LangChain's provider-independent message objects.

```mermaid
flowchart LR
    Q[Question] --> A{Agent LLM}
    A -- needs data --> T1[get_weather]
    A -- needs facts --> T2[Tavily web search]
    T1 --> A
    T2 --> A
    A -- done --> F[Final answer]
```

---

### 8. Persistent agent memory: [`checkpointers.py`](checkpointers.py)

An agent whose conversations are **saved in PostgreSQL**, so memory survives restarts, with separate sessions you can switch between.

**Concepts:**

- **Checkpointers.** After every step, LangGraph saves a snapshot of the agent's state. `PostgresSaver` stores those snapshots in Postgres, and `checkpointer.setup()` creates the tables.
- **Threads (sessions).** Each conversation has a `thread_id`. Typing `ch` switches between `session_1` and `session_2`, and each keeps its own separate history. For example, asking "who is the president" gave a different answer depending on whether that session had been discussing Nigeria or Niger.
- **Middleware.** `SummarizationMiddleware` automatically summarizes old messages once the history passes 500 tokens and keeps the last 5. This is the same idea as my hand-written version in project 1, now built into the framework.
- **Reading state back.** `agent.get_state(config)` returns everything stored for a thread.

What's in the database:

| Table | Purpose |
|---|---|
| `checkpoints` | A snapshot of the state after each graph step, linked to the previous one (`parent_checkpoint_id`) |
| `checkpoint_blobs` | The serialized state data (e.g. the `messages` list) in msgpack format |
| `checkpoint_writes` | What each step wrote (new messages, routing to the next node) |
| `checkpoint_migrations` | Schema version tracking |

---

### 9. LangGraph fundamentals: [`graph.py`](graph.py)

A deliberately minimal graph, with no LLM, to learn the building blocks.

**Concepts:**

- **State.** A `TypedDict` (`Essay`) holds the shared data that flows through the graph.
- **Nodes.** Plain functions that take the state and return **only the fields they change**. LangGraph merges those changes into the state.
- **Edges.** `START → write_essay → score_essay → END` define the order.
- **`compile()` and `invoke()`.** Turn the builder into a runnable graph and run it with an initial state.

---

### 10. Agentic workflow (write → review → revise): [`graphy1.py`](graphy1.py)

A **self-improving content workflow**: you type a topic, a writer node researches it on the web and writes a paragraph, a strict reviewer node scores it, and the graph loops back for revisions until the draft is good enough.

**Concepts:**

- **Workflows vs. agents.** Here *I* design the control flow as a graph, and the LLM does the work inside each node. That makes it predictable and easy to debug, while the nodes themselves can still be agentic.
- **Conditional edges and loops.** `should_revise` routes to `END` if the score reaches 10 or after 3 revisions, and otherwise back to `write_draft`. The revision cap stops it from looping forever.
- **Feedback loop.** The reviewer's feedback is saved in state and added to the writer's next prompt.
- **A hand-written tool-calling loop inside a node.** The writer uses `llm.bind_tools([web_search])`. I wrote the loop myself instead of using `create_agent`: run the requested Tavily searches, return the results as `ToolMessage`s, and repeat up to 3 rounds. If the model still hasn't finished, it has to write with what it has.
- **Robust parsing.** The reviewer's `Score:` / `Feedback:` reply is parsed with regex, so small format changes (like `**Score:** 7/10`) don't crash the graph.

```mermaid
flowchart TD
    START([START]) --> W[write_draft<br/>LLM + Tavily search]
    W --> R[review_draft<br/>strict 1-10 score + feedback]
    R --> D{should_revise}
    D -- "score ≥ 10<br/>or 3 revisions" --> END([END])
    D -- otherwise --> W
```

---

### 11. Multi-agent orchestration: [`multi_agent.py`](multi_agent.py)

A **supervisor agent** that delegates questions to specialist agents: a fruit expert and a vegetable expert, each with its own tools.

**Concepts:**

- **Agents as tools.** Each specialist agent is wrapped in a normal function (`ask_fruit_expert`, `ask_veggie_expert`) and given to the supervisor as a tool. The supervisor never answers directly; it decides **who** should answer.
- **Separation of concerns.** Each specialist has a narrow system prompt and only the tools it needs, which keeps its behaviour focused and reliable.
- **Supervisor pattern.** This is the basic shape behind larger multi-agent systems, such as a research agent, a coding agent and a review agent coordinated by an orchestrator.

```mermaid
flowchart TD
    Q["Is a tomato a fruit?"] --> S{Supervisor agent}
    S -- fruit question --> F[Fruit expert agent]
    S -- veggie question --> V[Veggie expert agent]
    F --> FT[fruit_info tool]
    V --> VT[veggie_info tool]
    F --> S
    V --> S
    S --> A[Final answer]
```

**Single agent vs. multi-agent:**

| | Single agent ([`agent.py`](agent.py)) | Multi-agent ([`multi_agent.py`](multi_agent.py)) |
|---|---|---|
| Structure | One LLM with all the tools | A supervisor routing to specialists |
| Best for | Small, focused tasks | Many domains or tools; complex tasks |
| Trade-off | Simpler and cheaper | More LLM calls, but each agent stays focused |

---

## Running the projects

### 1. Prerequisites

- Python 3.14 and [Pipenv](https://pipenv.pypa.io)
- A free [Groq API key](https://console.groq.com/keys)
- A [Tavily API key](https://app.tavily.com), for `agent.py` and `graphy1.py`
- PostgreSQL, only for `checkpointers.py`. On macOS: `brew install postgresql@18 && brew services start postgresql@18`

### 2. Install

```bash
git clone <this-repo-url>
cd ai-learning-01
pipenv install
cp .env.example .env      # then fill in your keys
```

For `checkpointers.py`, create the database once:

```bash
createdb agent_memory
```

### 3. Run any project

```bash
pipenv run python chat_bot.py
pipenv run python sentiment_analysis.py
pipenv run python embedding.py
pipenv run python rag.py
pipenv run python pydantic_validation.py
pipenv run python prompt_template.py
pipenv run python agent.py
pipenv run python checkpointers.py
pipenv run python graph.py
pipenv run python graphy1.py
pipenv run python multi_agent.py
```

The interactive scripts take your input in the terminal. Type `q` to quit.

---

## Lessons from debugging

Real problems I hit along the way, and what they taught me:

| Problem | Cause | Fix / lesson |
|---|---|---|
| `NSException ... MPSNDArray` crash on Mac | PyTorch tried to use the Apple GPU (MPS), which isn't fully supported on my macOS version | Force the CPU: `device="cpu"`. Small models are fast enough on the CPU. |
| `langchain-chroma` wouldn't install | Python 3.15 was too new: `onnxruntime` (a Chroma dependency) had no 3.15 build yet | The newest Python isn't always best. Check that your dependencies support it. I moved the project to 3.14. |
| `Missing credentials` error | A typo in the env var name: `GROQ_APIT_KEY` | `os.getenv` silently returns `None`, so check your env var names carefully. |
| `list indices must be integers` | `semantic_search` returns *one list of results per query*: `results[0][0]` | Always check the shape of what a library returns. |
| Global counter not updating | A missing `f` prefix: `"{total_tokens}"` printed literally | Python f-strings need the `f`. |
| Token limit never triggered | `total_tokens == 100` while totals jump by hundreds at a time | Use `>=` for thresholds, never `==`. |
| `TypeError: dict * list` in the summarizer | Wrote `{...} * messages` instead of `[{...}, *messages]` | Unpacking (`*`) belongs inside the list. |
| Streaming responses had no token usage | Streamed chunks don't include usage by default | Pass `stream_options={'include_usage': True}`. |

---

## Key concepts glossary

| Term | Meaning |
|---|---|
| **Token** | A piece of text (roughly ¾ of a word) that LLMs read and charge for |
| **Context window** | The maximum number of tokens a model can consider at once |
| **System prompt** | Instructions that set the model's role and rules |
| **Few-shot prompting** | Showing the model example inputs and outputs before the real input |
| **Zero-shot** | Doing a task with no task-specific examples or training |
| **Embedding** | A vector of numbers that represents the meaning of text |
| **Vector database** | A database optimized for finding similar embeddings (e.g. Chroma) |
| **RAG** | Retrieving relevant documents and adding them to the prompt so answers are grounded |
| **Structured output** | Forcing an LLM to return data that matches a schema |
| **Tool calling** | An LLM requesting that a function be run, with arguments it chooses |
| **Agent** | An LLM in a loop that decides which tools to use until the task is done |
| **Workflow** | A developer-defined sequence or graph of steps, with LLMs doing the work inside the steps |
| **Checkpointer** | Saves agent state after each step, for persistent memory |
| **Multi-agent system** | Several specialized agents coordinated by a supervisor |

---

*AI Learning 01 is a learning log. The code favours clarity over production-hardening.*
