# Constrained Decoding & Structured Output

Techniques for guaranteeing valid structured output from language models: JSON-mode schema enforcement, grammar-guided decoding with context-free grammars, regex finite-state-machine constraints, and function calling with argument extraction. Instead of hoping the model produces valid JSON or SQL, these methods make invalid output impossible by construction.

## Theory & Background

### The Problem: LLMs Don't Respect Structure

Language models generate text one token at a time by sampling from a probability distribution over the vocabulary. Nothing in this process guarantees the output will be valid JSON, syntactically correct SQL, or a properly formatted function call. You can ask nicely in the prompt, but prompting is probabilistic — it works most of the time, fails unpredictably, and degrades under pressure (long outputs, complex schemas, rare formats).

The core insight behind constrained decoding is simple: instead of filtering bad outputs after generation, prevent them during generation. At each decoding step, before the model samples the next token, we mask out every token that would lead to an invalid output. The model can only "see" tokens that keep the output on a valid path. This turns structured generation from a best-effort heuristic into a guarantee.

Think of it like guardrails on a bowling lane. The model still chooses where to aim (the probability distribution still matters for quality), but it physically cannot throw the ball into the gutter (produce invalid structure).

### How Constrained Decoding Works

The general framework applies regardless of the specific constraint type (JSON schema, grammar, regex). At each generation step $t$, the model produces logits $z_t \in \mathbb{R}^{|V|}$ over the vocabulary $V$. We compute a binary mask $m_t \in \{0, 1\}^{|V|}$ where $m_t[i] = 1$ if token $i$ is valid given the current generation state, and $m_t[i] = 0$ otherwise. The constrained logits are:

```math
\tilde{z}_t[i] = \begin{cases} z_t[i] & \text{if } m_t[i] = 1 \\ -\infty & \text{if } m_t[i] = 0 \end{cases}
```

After masking, we sample from the modified distribution:

```math
p_t = \text{softmax}(\tilde{z}_t)
```

Tokens with $-\infty$ logits get zero probability after softmax, so they can never be selected. The remaining tokens compete among themselves based on the model's original preferences. This preserves output quality — the model still picks the most natural continuation, just within the valid set.

```mermaid
flowchart TD
    LLM["LLM Forward Pass"] --> Logits["Raw Logits z_t ∈ ℝ^|V|"]
    State["Constraint State"] --> Mask["Compute Valid Token Mask m_t"]
    Logits --> Apply["Apply Mask: z̃_t = z_t ⊙ m_t + (1-m_t)·(-∞)"]
    Mask --> Apply
    Apply --> Sample["Sample token ~ softmax(z̃_t)"]
    Sample --> Update["Update Constraint State"]
    Update --> State
    Sample --> Output["Append to Output"]
    Output --> Done{Complete?}
    Done -->|No| LLM
    Done -->|Yes| Result["Valid Structured Output"]
```

### JSON Schema Enforcement

JSON-mode generation constrains the model to produce output that conforms to a specific JSON schema. The constraint state tracks where we are in the JSON structure: which object we're inside, which key we're generating, what type the current value must be, and which required fields remain.

The state machine for JSON generation walks through a predictable sequence of structural tokens. After an opening `{`, the only valid tokens are string keys (from the schema's property list) or `}` (if all required fields are present). After a key and `:`, the valid tokens depend on the property's type — string values for `"type": "string"`, digits for `"type": "integer"`, `true`/`false` for `"type": "boolean"`, and so on.

For enum constraints, the valid set narrows further. If a property has `"enum": ["red", "green", "blue"]`, only those three string values are allowed. For `"pattern"` constraints, the validator checks partial matches as the string is generated character by character.

```mermaid
stateDiagram-v2
    [*] --> ObjectStart : emit open brace
    ObjectStart --> Key : next required/optional key
    Key --> Separator : emit colon
    Separator --> StringValue : type = string
    Separator --> NumberValue : type = number/integer
    Separator --> BoolValue : type = boolean
    Separator --> NestedObject : type = object
    Separator --> ArrayValue : type = array
    StringValue --> NextField : emit comma
    NumberValue --> NextField : emit comma
    BoolValue --> NextField : emit comma
    NestedObject --> NextField : emit comma
    ArrayValue --> NextField : emit comma
    NextField --> Key : more fields
    NextField --> ObjectEnd : all required done
    ObjectEnd --> [*] : emit close brace
```

### Grammar-Guided Decoding (CFG)

For more complex structural constraints — SQL queries, code snippets, mathematical expressions — we use context-free grammars (CFGs). A CFG defines the valid syntax through production rules. For example, a simple SQL grammar might include:

```
query    → SELECT columns FROM table where_clause
columns  → column | column , columns
where_clause → WHERE condition | ε
condition → column operator value
```

At each decoding step, we maintain a parse stack that tracks which non-terminals are currently being expanded. The valid next tokens are the terminals that can appear at the current position according to the grammar. This is computed by looking at the top of the parse stack, finding all productions for that non-terminal, and collecting the first terminals of each production (the FIRST set).

The time complexity of computing the valid token mask at each step is $O(|P| \cdot |V|)$ where $|P|$ is the number of productions and $|V|$ is the vocabulary size. In practice, the grammar is small relative to the vocabulary, so this is fast.

```mermaid
sequenceDiagram
    participant LLM as Language Model
    participant Parser as CFG Parser
    participant Stack as Parse Stack
    participant Mask as Token Masker

    LLM->>Parser: Request valid tokens
    Parser->>Stack: Check top symbol
    Stack-->>Parser: Non-terminal: query
    Parser->>Parser: Expand FIRST set
    Parser-->>Mask: Valid terminals: {SELECT}
    Mask-->>LLM: Masked logits
    LLM->>LLM: Sample "SELECT"
    LLM->>Stack: Push production body
    Note over Stack: [columns, FROM, table, where_clause]
    LLM->>Parser: Request valid tokens
    Parser->>Stack: Check top symbol
    Stack-->>Parser: Non-terminal: columns
    Parser-->>Mask: Valid terminals: {name, id, age, ...}
    Mask-->>LLM: Masked logits
```

### Regex Finite State Machine

For pattern-level constraints (phone numbers, emails, dates, IDs), regex-constrained generation converts a regular expression into a deterministic finite automaton (DFA) and uses it to mask tokens during generation.

The construction follows the standard Thompson's construction pipeline: regex → NFA → DFA (via subset construction) → minimized DFA. During generation, we track the current DFA state. At each step, a token is valid if and only if every character in the token, consumed sequentially, leads to a valid transition in the DFA (not a dead state) and the final state after consuming all characters is either an accepting state or has at least one path to an accepting state.

For a DFA with $|Q|$ states and a vocabulary of $|V|$ tokens with average length $\bar{l}$, the per-step masking cost is $O(|V| \cdot \bar{l})$ — we simulate each token through the DFA. This can be precomputed into a lookup table indexed by (state, token) for $O(1)$ per-token lookup at the cost of $O(|Q| \cdot |V|)$ memory.

```math
\delta^*(q, t) = \delta(\delta(\cdots\delta(q, c_1), c_2)\cdots, c_n)
```

where $\delta$ is the DFA transition function, $q$ is the current state, and $t = c_1 c_2 \cdots c_n$ is the token string. Token $t$ is valid from state $q$ if $\delta^*(q, t)$ is not a dead state and can reach an accepting state.

### Function Calling

Function calling is constrained decoding applied to tool use. Given a set of available functions with typed signatures, the model must produce: (1) the name of the function to call, and (2) arguments that match the function's parameter types.

The routing step scores each available function against the prompt using keyword overlap and semantic similarity. The argument extraction step parses the model's output into typed parameters, validating each against the function signature. If extraction fails, the system retries with a more constrained prompt.

```mermaid
flowchart LR
    subgraph Routing
        Prompt["User Prompt"] --> Score["Score Functions"]
        Functions["Available Functions"] --> Score
        Score --> Select["Select Best Match"]
    end
    subgraph Extraction
        Select --> Generate["Generate Arguments"]
        Schema["Function Schema"] --> Constrain["Constrain Output"]
        Generate --> Constrain
        Constrain --> Parse["Parse & Validate"]
    end
    subgraph Execution
        Parse --> Execute["Call Function"]
        Execute --> Result["Return Result"]
        Execute -->|Error| Retry["Retry with Feedback"]
        Retry --> Generate
    end
```

### Tradeoffs and Alternatives

| Approach | Guarantee | Latency Overhead | Flexibility |
|----------|-----------|-----------------|-------------|
| Prompt engineering | None (probabilistic) | Zero | High — any format |
| Output parsing + retry | Eventual (with retries) | Variable (1-3x on failure) | High |
| JSON-mode (schema mask) | Structural validity | ~5-15% per token | Schema-bound |
| Grammar-guided (CFG) | Syntactic validity | ~10-20% per token | Grammar-bound |
| Regex FSM | Pattern validity | ~5-10% per token | Pattern-bound |

Constrained decoding adds latency at each token step (computing the mask), but eliminates retry loops entirely. For applications where invalid output triggers expensive downstream failures — database queries, API calls, financial transactions — the per-token overhead is negligible compared to the cost of retries or silent errors.

The main limitation is expressiveness: JSON schemas can't express cross-field dependencies (e.g., "if country is US, zip must be 5 digits"), CFGs can't express context-sensitive constraints, and regex can't express recursive structure. In practice, combining multiple constraint types covers most real-world needs.

### Key References

- Willard & Louf, "Efficient Guided Generation for Large Language Models" (2023) — [arXiv:2307.09702](https://arxiv.org/abs/2307.09702)
- Koo et al., "Benchmarking Cognitive Biases in LLMs as Evaluators" (2023) — Outlines library
- Scholak et al., "PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding" (2021) — [arXiv:2109.05093](https://arxiv.org/abs/2109.05093)
- Shin et al., "Constrained Language Models Yield Few-Shot Semantic Parsers" (2021) — [arXiv:2104.08768](https://arxiv.org/abs/2104.08768)
- Geng et al., "Grammar-Constrained Decoding for Structured NLP Tasks" (2023) — [arXiv:2305.13971](https://arxiv.org/abs/2305.13971)

## Real-World Applications

Constrained decoding solves a critical production problem: LLMs that need to produce machine-readable output (JSON, SQL, API calls) fail unpredictably with prompt-only approaches. These techniques guarantee valid structure, eliminating retry loops and silent data corruption.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Enterprise SaaS | Structured data extraction from documents (invoices, contracts, forms) into validated JSON | Eliminates manual correction of malformed extractions; 99.9%+ valid output vs ~85% with prompting alone |
| Database & Analytics | Natural language to SQL translation with grammar guarantees | Zero syntax errors in generated queries; safe to execute without human review |
| Developer Tools | Function calling in coding assistants and IDE plugins | Reliable tool invocation with typed arguments; no argument parsing failures |
| Healthcare | Extracting structured patient data (ICD codes, dosages, dates) from clinical notes | Guaranteed format compliance for downstream EHR systems; reduces data entry errors |
| Financial Services | Generating structured trade orders, compliance reports, and risk assessments | Format-valid output for regulatory systems; eliminates costly format-related trade failures |

## Project Structure

```
constrained-decoding/
├── src/
│   ├── __init__.py
│   ├── json_mode/
│   │   ├── __init__.py
│   │   ├── schema_enforcer.py    # JSON schema → token constraints
│   │   ├── generator.py          # Schema-guided generation loop
│   │   └── validator.py          # Output validation against schema
│   ├── grammar/
│   │   ├── __init__.py
│   │   ├── cfg_parser.py         # EBNF → CFG representation
│   │   ├── token_mask.py         # Grammar-based token masking
│   │   └── guided_decode.py      # Grammar-guided decoding loop
│   ├── regex/
│   │   ├── __init__.py
│   │   ├── regex_fsm.py          # Regex → NFA → DFA construction
│   │   └── constrained.py        # Regex-constrained generation
│   ├── function_calling/
│   │   ├── __init__.py
│   │   ├── router.py             # Function selection and scoring
│   │   ├── arg_extractor.py      # Argument extraction and typing
│   │   └── executor.py           # Function execution with retries
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py            # Constraint satisfaction metrics
├── schemas/
│   ├── sample_schema.json        # Example JSON schema
│   └── sample_grammar.ebnf       # Example EBNF grammar
├── configs/
│   └── generation_config.yaml    # Pipeline configuration
├── notebooks/
│   └── walkthrough.ipynb         # End-to-end demonstration
├── requirements.txt
└── README.md
```

## Quick Start

```bash
cd constrained-decoding
pip install -r requirements.txt

# JSON-mode: generate valid JSON from a schema
python -m src.json_mode.generator --schema schemas/sample_schema.json --prompt "Extract person info"

# Grammar-guided: generate syntactically valid SQL
python -m src.grammar.guided_decode --grammar schemas/sample_grammar.ebnf --prompt "Find all users over 25"

# Regex-constrained: generate text matching a pattern
python -m src.regex.constrained --pattern "\\d{3}-\\d{3}-\\d{4}" --prompt "Generate a phone number"

# Function calling: route and execute a function call
python -m src.function_calling.executor --prompt "What is the weather in Seattle?"

# Evaluate constraint satisfaction
python -m src.evaluation.metrics --mode json --schema schemas/sample_schema.json --num-samples 20
```

## Implementation Details

### What Makes This Non-Trivial

- **State tracking across token boundaries**: JSON schema enforcement must track nested object depth, which required fields remain, and what types are expected — all updated incrementally as each token is generated. A single missed state transition produces invalid output.

- **Grammar FIRST set computation**: Computing which tokens can appear next in a CFG requires walking the grammar's production rules, handling nullable non-terminals (ε-productions), and avoiding infinite recursion in left-recursive grammars. The implementation caches FIRST sets and recomputes only when the parse stack changes.

- **DFA construction from regex**: Thompson's construction produces an NFA with ε-transitions, which must be converted to a DFA via subset construction. The DFA can have exponentially more states than the NFA in the worst case, so the implementation uses lazy state construction — only building DFA states as they're reached during generation.

- **Token-level vs character-level masking**: LLM tokens are subwords (e.g., "hel", "lo"), not characters. A token is valid only if every character in it maintains a valid constraint state. This requires simulating each candidate token character-by-character through the constraint automaton, which is the main source of per-step latency.

- **Function routing without embeddings**: The router uses TF-IDF keyword scoring rather than neural embeddings, making it fully offline and dependency-free. This trades some semantic understanding for zero-latency routing that works without GPU or API access.
