"""EBNF grammar parser for context-free grammar representation.

Parses EBNF grammar definitions (from .ebnf files or strings) into a
structured CFG with production rules, terminals, and non-terminals.
Supports alternation (|), optional groups (?), repetition (*), and
grouping with parentheses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Production:
    """A single production rule in the grammar.

    Attributes:
        head: The non-terminal on the left side of the rule.
        body: Sequence of symbols (terminals and non-terminals) on the right.
        is_epsilon: Whether this is an epsilon (empty) production.
    """
    head: str
    body: list[str]
    is_epsilon: bool = False

    def __repr__(self) -> str:
        rhs = " ".join(self.body) if self.body else "ε"
        return f"{self.head} → {rhs}"


@dataclass
class Grammar:
    """Context-free grammar representation.

    Attributes:
        productions: All production rules indexed by head non-terminal.
        terminals: Set of terminal symbols.
        non_terminals: Set of non-terminal symbols.
        start_symbol: The grammar's start symbol.
    """
    productions: dict[str, list[Production]] = field(default_factory=dict)
    terminals: set[str] = field(default_factory=set)
    non_terminals: set[str] = field(default_factory=set)
    start_symbol: str = ""

    def add_production(self, prod: Production) -> None:
        """Add a production rule to the grammar.

        Args:
            prod: Production rule to add.
        """
        self.non_terminals.add(prod.head)
        if prod.head not in self.productions:
            self.productions[prod.head] = []
        self.productions[prod.head].append(prod)

        for symbol in prod.body:
            if not symbol.startswith("<") and symbol not in ("ε", ""):
                self.terminals.add(symbol)

    def get_productions(self, non_terminal: str) -> list[Production]:
        """Get all productions for a given non-terminal.

        Args:
            non_terminal: The non-terminal to look up.

        Returns:
            List of productions with this non-terminal as head.
        """
        return self.productions.get(non_terminal, [])


class CFGParser:
    """Parser for EBNF grammar definitions.

    Converts EBNF notation into a normalized CFG with explicit production
    rules. Handles alternation, optional groups, repetition, and string
    literals.

    Example EBNF input:
        query = "SELECT" columns "FROM" table [where_clause] ;
        columns = column {"," column} ;
        column = "name" | "age" | "id" ;
    """

    # Regex patterns for EBNF elements
    _RULE_PATTERN = re.compile(r"^\s*(\w+)\s*=\s*(.+?)\s*;\s*$")
    _STRING_LITERAL = re.compile(r'"([^"]*)"')
    _OPTIONAL = re.compile(r"\[([^\]]+)\]")
    _REPETITION = re.compile(r"\{([^}]+)\}")

    def __init__(self) -> None:
        self._aux_counter: int = 0

    def parse_file(self, path: str) -> Grammar:
        """Parse an EBNF grammar file into a CFG.

        Args:
            path: Path to the .ebnf grammar file.

        Returns:
            Grammar object with all production rules.
        """
        with open(path, "r") as f:
            content = f.read()
        return self.parse_string(content)

    def parse_string(self, text: str) -> Grammar:
        """Parse an EBNF grammar string into a CFG.

        Args:
            text: EBNF grammar text with semicolon-terminated rules.

        Returns:
            Grammar object with all production rules.
        """
        grammar = Grammar()
        self._aux_counter = 0

        lines = self._normalize_lines(text)

        for line in lines:
            match = self._RULE_PATTERN.match(line)
            if not match:
                continue

            name = match.group(1)
            body_str = match.group(2).strip()

            if not grammar.start_symbol:
                grammar.start_symbol = f"<{name}>"

            self._parse_rule(name, body_str, grammar)

        self._classify_symbols(grammar)
        return grammar

    def _normalize_lines(self, text: str) -> list[str]:
        """Normalize multi-line rules into single lines."""
        text = re.sub(r"//[^\n]*", "", text)
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        text = re.sub(r"\n\s+", " ", text)
        rules: list[str] = []
        for segment in text.split(";"):
            segment = segment.strip()
            if segment:
                rules.append(segment + " ;")
        return rules

    def _parse_rule(self, name: str, body_str: str, grammar: Grammar) -> None:
        """Parse a single EBNF rule into CFG productions."""
        head = f"<{name}>"
        for alt in self._split_alternatives(body_str):
            symbols = self._parse_symbols(alt.strip(), grammar)
            if symbols:
                grammar.add_production(Production(head=head, body=symbols))
            else:
                grammar.add_production(Production(head=head, body=[], is_epsilon=True))

    def _split_alternatives(self, body: str) -> list[str]:
        """Split rule body on top-level | operators."""
        alts: list[str] = []
        depth = 0
        current: list[str] = []
        for c in body:
            if c in ("(", "[", "{"):
                depth += 1
                current.append(c)
            elif c in (")", "]", "}"):
                depth -= 1
                current.append(c)
            elif c == "|" and depth == 0:
                alts.append("".join(current).strip())
                current = []
            else:
                current.append(c)
        remaining = "".join(current).strip()
        if remaining:
            alts.append(remaining)
        return alts

    def _parse_symbols(self, text: str, grammar: Grammar) -> list[str]:
        """Parse symbol sequence: literals, optionals, repetitions, references."""
        symbols: list[str] = []
        i, text = 0, text.strip()
        while i < len(text):
            if text[i].isspace():
                i += 1
            elif text[i] == '"':
                end = text.index('"', i + 1)
                symbols.append(text[i + 1:end])
                i = end + 1
            elif text[i] == "[":
                end = self._find_matching(text, i, "[", "]")
                symbols.append(self._make_aux(grammar, text[i + 1:end], optional=True))
                i = end + 1
            elif text[i] == "{":
                end = self._find_matching(text, i, "{", "}")
                symbols.append(self._make_aux(grammar, text[i + 1:end], repetition=True))
                i = end + 1
            elif text[i].isalpha() or text[i] == "_":
                end = i
                while end < len(text) and (text[end].isalnum() or text[end] == "_"):
                    end += 1
                symbols.append(f"<{text[i:end]}>")
                i = end
            else:
                i += 1
        return symbols

    def _find_matching(self, text: str, start: int, open_c: str, close_c: str) -> int:
        """Find matching closing bracket."""
        depth = 0
        for i in range(start, len(text)):
            if text[i] == open_c:
                depth += 1
            elif text[i] == close_c:
                depth -= 1
                if depth == 0:
                    return i
        return len(text) - 1

    def _make_aux(self, grammar: Grammar, inner: str,
                  optional: bool = False, repetition: bool = False) -> str:
        """Create auxiliary non-terminal for optional/repetition groups."""
        self._aux_counter += 1
        aux = f"<_aux_{self._aux_counter}>"
        inner_symbols = self._parse_symbols(inner, grammar)
        if optional:
            grammar.add_production(Production(head=aux, body=inner_symbols))
            grammar.add_production(Production(head=aux, body=[], is_epsilon=True))
        elif repetition:
            grammar.add_production(Production(head=aux, body=inner_symbols + [aux]))
            grammar.add_production(Production(head=aux, body=[], is_epsilon=True))
        return aux

    def _classify_symbols(self, grammar: Grammar) -> None:
        """Classify all symbols as terminals or non-terminals."""
        for prods in grammar.productions.values():
            for prod in prods:
                for sym in prod.body:
                    if sym.startswith("<") and sym.endswith(">"):
                        grammar.non_terminals.add(sym)
                    elif sym:
                        grammar.terminals.add(sym)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Parse EBNF grammar to CFG")
    parser.add_argument("--grammar", type=str, required=True, help="Path to .ebnf file")
    args = parser.parse_args()
    cfg_parser = CFGParser()
    grammar = cfg_parser.parse_file(args.grammar)
    print(f"Start: {grammar.start_symbol}, Terminals: {sorted(grammar.terminals)}")
    for head, prods in grammar.productions.items():
        for prod in prods:
            print(f"  {prod}")
