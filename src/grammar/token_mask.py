"""Grammar-based token masking for constrained decoding.

Given a parse state in a context-free grammar, computes which tokens
from the vocabulary are valid next. Returns a boolean mask that can
be applied to LLM logits before sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.grammar.cfg_parser import Grammar, Production


@dataclass
class ParseState:
    """Tracks the current position in a grammar derivation.

    Attributes:
        stack: Parse stack of symbols to be expanded (top = index 0).
        generated: Tokens generated so far.
        depth: Current recursion depth for cycle detection.
    """
    stack: list[str] = field(default_factory=list)
    generated: list[str] = field(default_factory=list)
    depth: int = 0


class TokenMasker:
    """Computes valid token masks based on grammar parse state.

    Maintains a vocabulary and uses the grammar's FIRST sets to determine
    which tokens can appear at the current position in the derivation.

    Args:
        grammar: The context-free grammar to enforce.
        vocabulary: List of all possible tokens in the vocabulary.
    """

    def __init__(self, grammar: Grammar, vocabulary: list[str] | None = None) -> None:
        self.grammar = grammar
        self.vocabulary = vocabulary or self._build_vocabulary()
        self._first_cache: dict[str, set[str]] = {}
        self._compute_first_sets()

    def _build_vocabulary(self) -> list[str]:
        """Build vocabulary from grammar terminals.

        Returns:
            Sorted list of terminal symbols.
        """
        return sorted(self.grammar.terminals)

    def _compute_first_sets(self) -> None:
        """Compute FIRST sets for all non-terminals.

        Uses iterative fixed-point computation. FIRST(A) is the set of
        terminals that can appear as the first symbol in any derivation
        starting from A.
        """
        # Initialize FIRST sets
        for terminal in self.grammar.terminals:
            self._first_cache[terminal] = {terminal}

        for nt in self.grammar.non_terminals:
            self._first_cache[nt] = set()

        # Fixed-point iteration
        changed = True
        while changed:
            changed = False
            for nt in self.grammar.non_terminals:
                for prod in self.grammar.get_productions(nt):
                    new_firsts = self._first_of_sequence(prod.body)
                    old_size = len(self._first_cache[nt])
                    self._first_cache[nt].update(new_firsts)
                    if len(self._first_cache[nt]) > old_size:
                        changed = True

    def _first_of_sequence(self, symbols: list[str]) -> set[str]:
        """Compute FIRST set of a sequence of symbols.

        Args:
            symbols: Sequence of grammar symbols.

        Returns:
            Set of terminals that can start this sequence.
        """
        if not symbols:
            return {"ε"}

        result: set[str] = set()
        for symbol in symbols:
            symbol_first = self._first_cache.get(symbol, {symbol})
            result.update(symbol_first - {"ε"})
            if "ε" not in symbol_first:
                break
        else:
            result.add("ε")

        return result

    def initial_state(self) -> ParseState:
        """Create the initial parse state with the start symbol on the stack.

        Returns:
            ParseState with the grammar's start symbol ready for expansion.
        """
        return ParseState(stack=[self.grammar.start_symbol])

    def get_valid_mask(self, state: ParseState) -> list[bool]:
        """Compute a boolean mask over the vocabulary for valid next tokens.

        Args:
            state: Current parse state.

        Returns:
            List of booleans, one per vocabulary token. True = valid.
        """
        valid_tokens = self.get_valid_tokens(state)
        return [token in valid_tokens for token in self.vocabulary]

    def get_valid_tokens(self, state: ParseState) -> set[str]:
        """Compute the set of valid next tokens given the parse state.

        Args:
            state: Current parse state with symbol stack.

        Returns:
            Set of terminal symbols that are valid next.
        """
        if not state.stack:
            return set()

        top = state.stack[0]

        # If top is a terminal, only that terminal is valid
        if top in self.grammar.terminals:
            return {top}

        # If top is a non-terminal, return its FIRST set (minus epsilon)
        if top in self.grammar.non_terminals:
            firsts = self._first_cache.get(top, set())
            valid = firsts - {"ε"}

            # If epsilon is in FIRST, also include FIRST of the rest of stack
            if "ε" in firsts and len(state.stack) > 1:
                rest_state = ParseState(stack=state.stack[1:])
                valid.update(self.get_valid_tokens(rest_state))

            return valid

        return set()

    def advance(self, state: ParseState, token: str) -> ParseState | None:
        """Advance the parse state after consuming a token.

        Expands non-terminals on the stack until a terminal matches the
        given token, then pops it.

        Args:
            state: Current parse state.
            token: The token being consumed.

        Returns:
            New ParseState after consuming the token, or None if invalid.
        """
        return self._try_advance(list(state.stack), token, state.generated, 0)

    def _try_advance(
        self,
        stack: list[str],
        token: str,
        generated: list[str],
        depth: int,
    ) -> ParseState | None:
        """Recursively try to advance the parse state.

        Args:
            stack: Current symbol stack.
            token: Token to consume.
            generated: Previously generated tokens.
            depth: Recursion depth for cycle detection.

        Returns:
            New ParseState or None if no valid derivation exists.
        """
        if depth > 50:  # Prevent infinite recursion
            return None

        if not stack:
            return None

        top = stack[0]
        rest = stack[1:]

        # Terminal match
        if top in self.grammar.terminals:
            if top == token:
                return ParseState(
                    stack=rest,
                    generated=generated + [token],
                    depth=0,
                )
            return None

        # Non-terminal: try each production
        if top in self.grammar.non_terminals:
            for prod in self.grammar.get_productions(top):
                if prod.is_epsilon:
                    # Skip this non-terminal
                    result = self._try_advance(rest, token, generated, depth + 1)
                    if result is not None:
                        return result
                else:
                    new_stack = prod.body + rest
                    result = self._try_advance(
                        new_stack, token, generated, depth + 1
                    )
                    if result is not None:
                        return result

        return None

    def is_complete(self, state: ParseState) -> bool:
        """Check if the parse state represents a complete derivation.

        Args:
            state: Parse state to check.

        Returns:
            True if the stack is empty or all remaining symbols are nullable.
        """
        if not state.stack:
            return True

        # Check if all remaining symbols can derive epsilon
        for symbol in state.stack:
            if symbol in self.grammar.terminals:
                return False
            if symbol in self.grammar.non_terminals:
                firsts = self._first_cache.get(symbol, set())
                if "ε" not in firsts:
                    return False

        return True


if __name__ == "__main__":
    from src.grammar.cfg_parser import CFGParser
    import argparse

    parser = argparse.ArgumentParser(description="Grammar token masking demo")
    parser.add_argument("--grammar", type=str, required=True, help="Path to .ebnf file")
    args = parser.parse_args()

    cfg_parser = CFGParser()
    grammar = cfg_parser.parse_file(args.grammar)
    masker = TokenMasker(grammar)

    state = masker.initial_state()
    print(f"Vocabulary: {masker.vocabulary}")
    print(f"Initial valid tokens: {masker.get_valid_tokens(state)}")

    mask = masker.get_valid_mask(state)
    valid = [t for t, m in zip(masker.vocabulary, mask) if m]
    print(f"Mask valid tokens: {valid}")
