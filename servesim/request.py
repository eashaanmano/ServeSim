"""Request object shared by every module.

A request moves through: WAITING -> RUNNING -> (PREEMPTED -> WAITING ->) FINISHED.
Prefill progress (`prefilled`) and decode progress (`generated`) are tracked
separately so chunked prefill and recompute-preemption are exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class State(Enum):
    WAITING = 0
    RUNNING = 1
    SWAPPED = 2
    FINISHED = 3


@dataclass
class Request:
    rid: int
    arrival: float
    prompt_len: int
    output_len: int
    prefix_id: Optional[int] = None   # requests with the same id share a prompt prefix
    prefix_len: int = 0               # tokens of the prompt that are the shared prefix
    predicted_output_len: Optional[float] = None  # what an SJF predictor believes

    # --- mutable simulation state ---
    state: State = State.WAITING
    prefilled: int = 0                # tokens whose KV is resident and computed
    generated: int = 0                # output tokens emitted
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    token_times: List[float] = field(default_factory=list)
    preemptions: int = 0
    prefix_hit_tokens: int = 0        # tokens skipped thanks to the prefix cache (all admissions)
    admitted_time: Optional[float] = None

    # ------------------------------------------------------------------
    @property
    def known_tokens(self) -> int:
        """Prompt plus every token generated so far."""
        return self.prompt_len + self.generated

    @property
    def to_feed(self) -> int:
        """Tokens that must be fed through the model before the next token is emitted.

        1 during normal decode; the whole prompt on first admission; prompt+generated
        after a recompute-preemption (vLLM re-feeds everything as one prompt).
        A step that brings `prefilled` up to `known_tokens` emits one token.
        """
        return self.known_tokens - self.prefilled

    @property
    def in_prefill(self) -> bool:
        return self.to_feed > 1 or self.generated == 0

    @property
    def context_len(self) -> int:
        """Tokens currently held in KV for this request."""
        return self.prefilled

    @property
    def done(self) -> bool:
        return self.generated >= self.output_len

    def reset_for_recompute(self) -> None:
        self.prefilled = 0
        self.preemptions += 1
        self.state = State.WAITING

    def clone_fresh(self) -> "Request":
        """Copy with simulation state reset - lets one trace be replayed under many policies."""
        return Request(self.rid, self.arrival, self.prompt_len, self.output_len,
                       self.prefix_id, self.prefix_len, self.predicted_output_len)
