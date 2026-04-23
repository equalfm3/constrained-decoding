# Constrained Decoding & Structured Output

Techniques for reliable structured generation from LLMs: JSON-mode with schema enforcement, grammar-guided decoding (CFG), function calling router, and regex-constrained output. Guarantees valid output format.

## What This Covers

- JSON-mode: schema-enforced JSON generation
- Grammar-guided decoding: context-free grammar constraints
- Regex-constrained generation: token masking by regex
- Function calling: tool selection and argument extraction
- Structured output validation and retry logic
- Benchmarks: constraint satisfaction rate, latency overhead

## Structure

```
├── src/
│   ├── json_mode/
│   │   ├── schema_enforcer.py # JSON schema → token constraints
│   │   ├── generator.py       # Schema-guided generation
│   │   └── validator.py       # Output validation
│   ├── grammar/
│   │   ├── cfg_parser.py      # CFG definition & parsing
│   │   ├── token_mask.py      # Grammar-based token masking
│   │   └── guided_decode.py   # Grammar-guided decoding loop
│   ├── regex/
│   │   ├── regex_fsm.py       # Regex → finite state machine
│   │   └── constrained.py     # Regex-constrained generation
│   ├── function_calling/
│   │   ├── router.py          # Function/tool selection
│   │   ├── arg_extractor.py   # Argument extraction
│   │   └── executor.py        # Function execution
│   └── evaluation/
│       └── metrics.py         # Constraint satisfaction rate
├── schemas/
│   ├── sample_schema.json     # Example JSON schemas
│   └── sample_grammar.ebnf    # Example grammars
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# JSON-mode generation
python -m src.json_mode.generator --schema schemas/sample_schema.json --prompt "Extract the person's info"
# Grammar-guided generation
python -m src.grammar.guided_decode --grammar schemas/sample_grammar.ebnf --prompt "Generate a SQL query"
```
