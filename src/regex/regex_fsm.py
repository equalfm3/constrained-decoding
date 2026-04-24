"""Regex to finite state machine conversion.

Converts regular expression patterns to NFAs (Thompson's construction),
then to DFAs (subset construction). Tracks current state during generation
to determine which characters/tokens keep the FSM in a valid state.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class NFAState:
    """NFA state with character transitions and epsilon moves."""
    id: int
    transitions: dict[str, set[int]] = field(default_factory=dict)
    epsilon: set[int] = field(default_factory=set)
    is_accept: bool = False

    def add(self, char: str, target: int) -> None:
        """Add a character transition."""
        self.transitions.setdefault(char, set()).add(target)


@dataclass
class DFAState:
    """DFA state with deterministic character transitions."""
    id: int
    nfa_states: frozenset[int] = field(default_factory=frozenset)
    transitions: dict[str, int] = field(default_factory=dict)
    is_accept: bool = False


# Type alias for NFA fragment (start_id, accept_id)
Frag = tuple[int, int]


class RegexFSM:
    """Finite state machine built from a regular expression.

    Supports literals, character classes ([a-z]), quantifiers (*, +, ?, {n}),
    alternation (|), groups, and shorthand classes (\\d, \\w, \\s).

    Args:
        pattern: Regular expression pattern string.
    """

    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self._nc: int = 0
        self._nfa: dict[int, NFAState] = {}
        self._dfa: dict[int, DFAState] = {}
        self._dc: int = 0
        self.start_state: int = 0
        self.current_state: int = 0
        self.alphabet: set[str] = set()
        self._build(pattern)

    def _ns(self, accept: bool = False) -> NFAState:
        """Create a new NFA state."""
        s = NFAState(id=self._nc, is_accept=accept)
        self._nfa[self._nc] = s
        self._nc += 1
        return s

    def _build(self, pattern: str) -> None:
        """Build DFA from regex: pattern → NFA → DFA."""
        start, accept = self._to_nfa(pattern)
        for s in self._nfa.values():
            self.alphabet.update(s.transitions.keys())
        self._to_dfa(start, accept)

    def _to_nfa(self, pattern: str) -> Frag:
        """Convert regex pattern to NFA via Thompson's construction."""
        frags: list[Frag] = []
        i = 0
        while i < len(pattern):
            c = pattern[i]
            if c == "(":
                depth, j = 1, i + 1
                while j < len(pattern) and depth > 0:
                    depth += (1 if pattern[j] == "(" else (-1 if pattern[j] == ")" else 0))
                    j += 1
                frag, i = self._to_nfa(pattern[i + 1:j - 1]), j
            elif c == "[":
                j = pattern.index("]", i)
                frag, i = self._class_frag(self._parse_class(pattern[i + 1:j])), j + 1
            elif c == "|":
                left, frags = self._concat(frags), []
                right = self._to_nfa(pattern[i + 1:])
                return self._concat([self._alt(left, right)])
            elif c == "\\":
                i += 1
                chars = self._shorthand(pattern[i]) if i < len(pattern) else ["\\"]
                frag = self._class_frag(chars) if len(chars) > 1 else self._lit(chars[0])
                i += 1
            elif c == ".":
                frag, i = self._class_frag([chr(x) for x in range(32, 127)]), i + 1
            else:
                frag, i = self._lit(c), i + 1
            if i < len(pattern) and pattern[i] in "*+?{":
                q = pattern[i]
                if q == "*": frag, i = self._star(frag), i + 1
                elif q == "+": frag, i = self._plus(frag), i + 1
                elif q == "?": frag, i = self._opt(frag), i + 1
                elif q == "{":
                    j = pattern.index("}", i)
                    frag, i = self._repeat(frag, pattern[i + 1:j]), j + 1
            frags.append(frag)
        return self._concat(frags)

    def _lit(self, c: str) -> Frag:
        """NFA fragment for a single literal."""
        s, a = self._ns(), self._ns(True)
        s.add(c, a.id)
        return (s.id, a.id)

    def _class_frag(self, chars: list[str]) -> Frag:
        """NFA fragment for a character class."""
        s, a = self._ns(), self._ns(True)
        for c in chars:
            s.add(c, a.id)
        return (s.id, a.id)

    def _concat(self, frags: list[Frag]) -> Frag:
        """Concatenate NFA fragments with epsilon transitions."""
        if not frags:
            s = self._ns(True)
            return (s.id, s.id)
        if len(frags) == 1:
            return frags[0]
        for i in range(len(frags) - 1):
            self._nfa[frags[i][1]].is_accept = False
            self._nfa[frags[i][1]].epsilon.add(frags[i + 1][0])
        return (frags[0][0], frags[-1][1])

    def _alt(self, left: Frag, right: Frag) -> Frag:
        """NFA for alternation (left | right)."""
        s, a = self._ns(), self._ns(True)
        s.epsilon.update([left[0], right[0]])
        for fid in [left[1], right[1]]:
            self._nfa[fid].is_accept = False
            self._nfa[fid].epsilon.add(a.id)
        return (s.id, a.id)

    def _star(self, f: Frag) -> Frag:
        """NFA for Kleene star (zero or more)."""
        s, a = self._ns(), self._ns(True)
        s.epsilon.update([f[0], a.id])
        self._nfa[f[1]].is_accept = False
        self._nfa[f[1]].epsilon.update([f[0], a.id])
        return (s.id, a.id)

    def _plus(self, f: Frag) -> Frag:
        """NFA for one-or-more repetition."""
        s, a = self._ns(), self._ns(True)
        s.epsilon.add(f[0])
        self._nfa[f[1]].is_accept = False
        self._nfa[f[1]].epsilon.update([f[0], a.id])
        return (s.id, a.id)

    def _opt(self, f: Frag) -> Frag:
        """NFA for optional (zero or one)."""
        s, a = self._ns(), self._ns(True)
        s.epsilon.update([f[0], a.id])
        self._nfa[f[1]].is_accept = False
        self._nfa[f[1]].epsilon.add(a.id)
        return (s.id, a.id)

    def _repeat(self, f: Frag, spec: str) -> Frag:
        """NFA for {n} or {n,m} repetition."""
        parts = spec.split(",") if "," in spec else [spec, spec]
        lo = int(parts[0])
        hi = int(parts[1]) if parts[1] != parts[0] and parts[1] else lo
        frags = [self._copy(f) for _ in range(lo)]
        frags += [self._opt(self._copy(f)) for _ in range(hi - lo)]
        return self._concat(frags)

    def _copy(self, f: Frag) -> Frag:
        """Copy an NFA fragment with fresh states."""
        src = self._nfa[f[0]]
        s, a = self._ns(), self._ns(True)
        for c in src.transitions:
            s.add(c, a.id)
        if not src.transitions:
            s.epsilon.add(a.id)
        return (s.id, a.id)

    def _parse_class(self, spec: str) -> list[str]:
        """Parse character class like a-z0-9."""
        chars, i = [], 0
        while i < len(spec):
            if i + 2 < len(spec) and spec[i + 1] == "-":
                chars.extend(chr(c) for c in range(ord(spec[i]), ord(spec[i + 2]) + 1))
                i += 3
            else:
                chars.append(spec[i])
                i += 1
        return chars

    def _shorthand(self, c: str) -> list[str]:
        """Expand \\d, \\w, \\s shorthands."""
        if c == "d": return [str(d) for d in range(10)]
        if c == "w":
            return ([chr(x) for x in range(97, 123)] + [chr(x) for x in range(65, 91)]
                    + [str(d) for d in range(10)] + ["_"])
        if c == "s": return [" ", "\t", "\n", "\r"]
        return [c]

    def _eclosure(self, states: set[int]) -> frozenset[int]:
        """Compute epsilon closure of NFA state set."""
        stack, closure = list(states), set(states)
        while stack:
            for t in self._nfa.get(stack.pop(), NFAState(id=-1)).epsilon:
                if t not in closure:
                    closure.add(t)
                    stack.append(t)
        return frozenset(closure)

    def _to_dfa(self, nfa_start: int, nfa_accept: int) -> None:
        """Convert NFA to DFA via subset construction."""
        sc = self._eclosure({nfa_start})
        self._dfa[0] = DFAState(id=0, nfa_states=sc, is_accept=nfa_accept in sc)
        self._dc, self.start_state, self.current_state = 1, 0, 0
        smap: dict[frozenset[int], int] = {sc: 0}
        work = [sc]
        while work:
            cur = work.pop()
            cid = smap[cur]
            for ch in sorted(self.alphabet):
                nxt: set[int] = set()
                for nid in cur:
                    ns = self._nfa.get(nid)
                    if ns and ch in ns.transitions:
                        nxt.update(ns.transitions[ch])
                if not nxt: continue
                nc = self._eclosure(nxt)
                if nc not in smap:
                    smap[nc] = self._dc
                    self._dfa[self._dc] = DFAState(id=self._dc, nfa_states=nc, is_accept=nfa_accept in nc)
                    self._dc += 1
                    work.append(nc)
                self._dfa[cid].transitions[ch] = smap[nc]

    def reset(self) -> None:
        """Reset FSM to start state."""
        self.current_state = self.start_state

    def step(self, char: str) -> bool:
        """Advance FSM by one character. Returns True if transition is valid."""
        ds = self._dfa.get(self.current_state)
        if ds and char in ds.transitions:
            self.current_state = ds.transitions[char]
            return True
        return False

    def is_accepting(self) -> bool:
        """Check if current state is accepting."""
        ds = self._dfa.get(self.current_state)
        return ds is not None and ds.is_accept

    def can_reach_accept(self, state_id: int | None = None) -> bool:
        """Check if an accepting state is reachable from given state."""
        sid = state_id if state_id is not None else self.current_state
        visited: set[int] = set()
        stack = [sid]
        while stack:
            s = stack.pop()
            if s in visited: continue
            visited.add(s)
            ds = self._dfa.get(s)
            if ds is None: continue
            if ds.is_accept: return True
            stack.extend(t for t in ds.transitions.values() if t not in visited)
        return False

    def valid_next_chars(self) -> set[str]:
        """Get characters that are valid from current state."""
        ds = self._dfa.get(self.current_state)
        if ds is None:
            return set()
        return {ch for ch, t in ds.transitions.items() if self.can_reach_accept(t)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Regex FSM demo")
    parser.add_argument("--pattern", type=str, required=True)
    parser.add_argument("--test", type=str, default="")
    args = parser.parse_args()
    fsm = RegexFSM(args.pattern)
    print(f"Pattern: {args.pattern}, DFA states: {len(fsm._dfa)}")
    if args.test:
        fsm.reset()
        for c in args.test:
            print(f"  '{c}' -> valid={fsm.step(c)}, state={fsm.current_state}")
        print(f"Accepting: {fsm.is_accepting()}")
    else:
        print(f"Valid first chars: {sorted(fsm.valid_next_chars())}")
