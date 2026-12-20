# dim_borrow_checker.py — Ownership & Borrow Checker for Dim
#
# Operates on MIR (not AST) after the lowering pass.
# Implements Polonius-inspired loan invalidation analysis:
#   1. Track ownership moves via forward dataflow over the CFG
#   2. Issue loans for borrows
#   3. Check loan invalidation at mutation/move points
#   4. Check loans don't outlive their owners
#   5. Distinguish Copy types (i32, i64, f32, f64, bool) from Move types

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

from dim_mir import (
    MIRFunction, BasicBlock, Local, Place, Mutability, BorrowKind,
    MIRStatement, Assign, StorageLive, StorageDead, Borrow, Drop,
    Terminator, Goto, Branch, Call, PromptCall, Return,
    UseRValue, BorrowOperand, PlaceOperand, BinOpRValue, UnOpRValue,
    cfg_liveness, _successors_bb,
)
from dim_diagnostic import DiagnosticBag, Severity
from dim_token import Span


# ---------------------------------------------------------------------------
# Copy-type detection
# ---------------------------------------------------------------------------

# These PrimType.kind values are Copy — they can be used after a "move"
# because the value is simply duplicated rather than transferred.
_COPY_KINDS = frozenset({"i32", "i64", "f32", "f64", "bool", "Unit", "Never"})


def _is_copy_type(ty) -> bool:
    """Return True if *ty* is a Copy type (cheap bitwise duplication)."""
    if ty is None:
        return False
    # dim_types.PrimType has a `.kind` attribute
    kind = getattr(ty, "kind", None)
    if kind is not None:
        return kind in _COPY_KINDS
    # RefType (shared borrows) are Copy
    if type(ty).__name__ == "RefType":
        return not getattr(ty, "mutable", False)
    return False


# ---------------------------------------------------------------------------
# Move / borrow state tracked per local
# ---------------------------------------------------------------------------

class MoveState(Enum):
    Owned    = auto()   # Value is here and owned
    Moved    = auto()   # Value has been moved out → use is an error
    Borrowed = auto()   # Value is currently borrowed


@dataclass
class Loan:
    id:         int
    kind:       BorrowKind
    place:      Place          # The borrowed place
    issued_at:  Tuple[int, int]  # (block_id, stmt_index)
    region:     Set[Tuple[int, int]]  # Points where this loan is live


# ---------------------------------------------------------------------------
# Per-block abstract state (for the forward dataflow)
# ---------------------------------------------------------------------------

@dataclass
class BlockState:
    """Snapshot of borrow-checker state at a program point."""
    move_state:   Dict[int, MoveState]   # local.index → state
    active_loans: Dict[int, Loan]        # loan_id → Loan
    loans_on:     Dict[int, List[int]]   # local.index → [loan_ids]

    def copy(self) -> "BlockState":
        return BlockState(
            move_state=dict(self.move_state),
            active_loans={k: v for k, v in self.active_loans.items()},
            loans_on={k: list(v) for k, v in self.loans_on.items()},
        )

    @staticmethod
    def merge(a: "BlockState", b: "BlockState") -> "BlockState":
        """Merge two incoming states at a CFG join point (conservative)."""
        merged_move = {}  # type: Dict[int, MoveState]
        all_locals = set(a.move_state.keys()) | set(b.move_state.keys())
        for idx in all_locals:
            sa = a.move_state.get(idx, MoveState.Moved)
            sb = b.move_state.get(idx, MoveState.Moved)
            if sa == MoveState.Moved or sb == MoveState.Moved:
                # If moved on *any* incoming path → might be moved
                merged_move[idx] = MoveState.Moved
            elif sa == MoveState.Borrowed or sb == MoveState.Borrowed:
                merged_move[idx] = MoveState.Borrowed
            else:
                merged_move[idx] = MoveState.Owned

        # Active loans: intersect — a loan is only alive at the join if
        # it was alive on ALL incoming edges.
        common_loan_ids = set(a.active_loans.keys()) & set(b.active_loans.keys())
        merged_loans = {lid: a.active_loans[lid] for lid in common_loan_ids}

        merged_loans_on = {}  # type: Dict[int, List[int]]
        for idx in set(a.loans_on.keys()) | set(b.loans_on.keys()):
            ids_a = set(a.loans_on.get(idx, []))
            ids_b = set(b.loans_on.get(idx, []))
            common = ids_a & ids_b & common_loan_ids
            if common:
                merged_loans_on[idx] = list(common)

        return BlockState(merged_move, merged_loans, merged_loans_on)


# ---------------------------------------------------------------------------
# Borrow checker
# ---------------------------------------------------------------------------

class BorrowChecker:
    """
    Dim borrow checker operating on a single MIRFunction.

    Error codes emitted:
      E0040 — use of moved value
      E0041 — mutable borrow while already borrowed
      E0042 — shared borrow while mutably borrowed
      E0043 — dangling reference (borrow outlives owner)
      E0044 — assignment to immutable binding
    """

    def __init__(self, fn: MIRFunction, diag: DiagnosticBag):
        self.fn   = fn
        self.diag = diag
        self._loan_counter = 0

    # ── Entry ──────────────────────────────────────────────────────────────────

    def check(self):
        """Run the borrow checker using worklist-based forward dataflow."""
        if not self.fn.blocks:
            return

        # Ensure unique block IDs (MIR lowering may produce duplicates)
        self._renumber_blocks()

        # Build set of param indices for fast lookup
        param_indices = frozenset(p.index for p in self.fn.params)

        live_in, live_out = cfg_liveness(self.fn)
        block_map = {bb.id: bb for bb in self.fn.blocks}

        # Seed: entry block starts with all params Owned
        entry = BlockState(
            move_state={p.index: MoveState.Owned for p in self.fn.params},
            active_loans={},
            loans_on={},
        )

        # state_in[bb.id] = merged incoming state for block bb
        state_in = {}   # type: Dict[int, BlockState]
        state_out = {}  # type: Dict[int, BlockState]
        entry_id = self.fn.blocks[0].id
        state_in[entry_id] = entry

        # Worklist: process in topological-ish order, re-process when
        # a predecessor's output changes.
        worklist = [entry_id]
        visited = set()  # type: Set[int]

        # Safety: at most N*N iterations (N = number of blocks)
        max_iters = len(self.fn.blocks) * len(self.fn.blocks) + 1
        iters = 0

        while worklist and iters < max_iters:
            iters += 1
            bid = worklist.pop(0)
            bb = block_map.get(bid)
            if bb is None:
                continue

            incoming = state_in.get(bid)
            if incoming is None:
                continue

            # Only emit diagnostics on the first visit (avoid duplicate errors
            # from re-convergence).
            emit = bid not in visited
            visited.add(bid)

            # Process the block
            out_state = self._check_block(
                bb, incoming.copy(), live_out, emit=emit,
                param_indices=param_indices,
            )
            state_out[bid] = out_state

            # Propagate to successors
            for succ_bb in _successors_bb(bb, self.fn):
                sid = succ_bb.id
                old_in = state_in.get(sid)
                if old_in is None:
                    state_in[sid] = out_state.copy()
                    worklist.append(sid)
                else:
                    merged = BlockState.merge(old_in, out_state)
                    # Check if anything changed
                    if merged.move_state != old_in.move_state:
                        state_in[sid] = merged
                        worklist.append(sid)

    # ── Block-level analysis ───────────────────────────────────────────────────

    def _check_block(self, bb: BasicBlock, state: BlockState,
                     live_out: Dict[int, Set[int]],
                     emit: bool = True,
                     param_indices: frozenset = frozenset()) -> BlockState:
        for idx, stmt in enumerate(bb.stmts):
            self._check_stmt(stmt, bb.id, idx, state, emit, param_indices)
        if bb.terminator:
            self._check_terminator(bb.terminator, bb, live_out, state, emit)
        return state

    def _check_stmt(self, stmt: MIRStatement, block_id: int, stmt_idx: int,
                    state: BlockState, emit: bool,
                    param_indices: frozenset = frozenset()):
        if isinstance(stmt, StorageLive):
            # Mark as uninitialized — the first Assign will initialize it.
            # But skip for params: they are already Owned from the entry
            # state and StorageLive for params is redundant.
            if stmt.local.index not in param_indices:
                state.move_state[stmt.local.index] = MoveState.Moved

        elif isinstance(stmt, StorageDead):
            # Check no loans still active on this local
            local_idx = stmt.local.index
            live_loans = state.loans_on.get(local_idx, [])
            still_live = [lid for lid in live_loans if lid in state.active_loans]
            if still_live and emit:
                self.diag.error(
                    "E0043",
                    f"Value `{stmt.local.name or local_idx}` dropped while still borrowed",
                    hints=["ensure the borrow ends before the owner goes out of scope"]
                )
            state.move_state[local_idx] = MoveState.Moved

        elif isinstance(stmt, Assign):
            # Check RHS first (uses), then check LHS writeability
            self._check_rvalue_uses(stmt.rvalue, block_id, stmt_idx, state, emit)
            self._check_place_write(stmt.place, block_id, stmt_idx, state, emit)
            # After assignment, the destination is Owned
            state.move_state[stmt.place.local.index] = MoveState.Owned

        elif isinstance(stmt, Borrow):
            # Check the borrowed place is accessible
            local_idx = stmt.place.local.index
            ms = state.move_state.get(local_idx, MoveState.Moved)

            if ms == MoveState.Moved:
                if emit:
                    self.diag.error(
                        "E0040",
                        f"Use of moved value `{stmt.place.local.name or local_idx}`",
                        hints=["value was moved earlier; you cannot borrow a moved value"]
                    )
                return

            # Conflict check
            if stmt.kind == BorrowKind.Mutable:
                # Cannot mut-borrow if any active borrow exists
                existing = state.loans_on.get(local_idx, [])
                active   = [state.active_loans[lid] for lid in existing
                             if lid in state.active_loans]
                if active and emit:
                    kinds = ["mutable" if l.kind == BorrowKind.Mutable else "shared"
                             for l in active]
                    self.diag.error(
                        "E0041",
                        f"Cannot borrow `{stmt.place}` as mutable — "
                        f"already borrowed as {kinds[0]}",
                        hints=["mutable borrows require exclusive access; "
                               "end existing borrows first"]
                    )
            else:  # Shared borrow
                existing = state.loans_on.get(local_idx, [])
                active   = [state.active_loans[lid] for lid in existing
                             if lid in state.active_loans]
                mut_borrows = [l for l in active if l.kind == BorrowKind.Mutable]
                if mut_borrows and emit:
                    self.diag.error(
                        "E0042",
                        f"Cannot borrow `{stmt.place}` as immutable — "
                        f"already mutably borrowed",
                        hints=["end the mutable borrow before creating an immutable one"]
                    )

            # Issue new loan
            loan = Loan(
                id=self._loan_counter,
                kind=stmt.kind,
                place=stmt.place,
                issued_at=(block_id, 0),
                region=set(),
            )
            self._loan_counter += 1
            state.active_loans[loan.id] = loan
            state.loans_on.setdefault(local_idx, []).append(loan.id)

            # Mark borrowed place
            state.move_state[local_idx] = MoveState.Borrowed

        elif isinstance(stmt, Drop):
            self._retire_loans_on(stmt.place.local.index, state)
            state.move_state[stmt.place.local.index] = MoveState.Moved

    def _check_terminator(self, term: Terminator, bb: BasicBlock,
                           live_out: Dict[int, Set[int]],
                           state: BlockState, emit: bool):
        if isinstance(term, Return) and term.value:
            if isinstance(term.value, PlaceOperand):
                self._check_place_read(term.value.place, state, emit)
        elif isinstance(term, Call):
            for arg in term.args:
                if isinstance(arg, PlaceOperand):
                    local = arg.place.local
                    if _is_copy_type(local.ty):
                        # Copy type: just check it's readable, don't move
                        self._check_place_read(arg.place, state, emit)
                    else:
                        self._check_move(local, state, emit)
            if term.dest is not None:
                state.move_state[term.dest.local.index] = MoveState.Owned
        elif isinstance(term, PromptCall):
            if isinstance(term.input, PlaceOperand):
                self._check_place_read(term.input.place, state, emit)
            if term.dest is not None:
                state.move_state[term.dest.local.index] = MoveState.Owned

        # Retire loans whose borrowed local is not live after this block
        live_after = live_out.get(bb.id, set())
        to_retire = []  # type: List[int]
        for loan_id, loan in state.active_loans.items():
            if loan.place.local.index not in live_after:
                to_retire.append(loan_id)
        for lid in to_retire:
            del state.active_loans[lid]
            # Also un-mark the Borrowed state if no loans remain
            borrowed_idx = None
            for loan_id_check in to_retire:
                # Already deleted; handled below
                pass
        # Clean up loans_on and move_state for retired loans
        for local_idx, loan_ids in list(state.loans_on.items()):
            state.loans_on[local_idx] = [
                lid for lid in loan_ids if lid in state.active_loans
            ]
            # If no loans remain and state is Borrowed, revert to Owned
            if not state.loans_on[local_idx]:
                if state.move_state.get(local_idx) == MoveState.Borrowed:
                    state.move_state[local_idx] = MoveState.Owned

    # ── Helper checks ─────────────────────────────────────────────────────────

    def _check_rvalue_uses(self, rval, block_id: int, stmt_idx: int,
                           state: BlockState, emit: bool):
        if isinstance(rval, UseRValue):
            if isinstance(rval.operand, PlaceOperand):
                self._check_place_read(rval.operand.place, state, emit)
        elif isinstance(rval, BinOpRValue):
            for op in (rval.left, rval.right):
                if isinstance(op, PlaceOperand):
                    self._check_place_read(op.place, state, emit)
        elif isinstance(rval, UnOpRValue):
            if isinstance(rval.operand, PlaceOperand):
                self._check_place_read(rval.operand.place, state, emit)

    def _check_place_read(self, place: Place, state: BlockState, emit: bool):
        idx   = place.local.index
        ms = state.move_state.get(idx, MoveState.Moved)
        if ms == MoveState.Moved:
            if emit:
                self.diag.error(
                    "E0040",
                    f"Use of moved value `{place.local.name or idx}`",
                    hints=["the value was moved out of this place earlier"]
                )

    def _check_place_write(self, place: Place, block_id: int, stmt_idx: int,
                           state: BlockState, emit: bool):
        local = place.local
        # 1. Check mutability
        if local.mutability == Mutability.Not:
            ms = state.move_state.get(local.index, MoveState.Moved)
            if ms == MoveState.Owned:  # Only error if it was already initialised
                if emit:
                    self.diag.error(
                        "E0044",
                        f"Cannot assign to immutable binding `{local.name or local.index}`",
                        hints=["declare with `let mut` to allow mutation"]
                    )
        # 2. Check no active borrows on this place
        existing = state.loans_on.get(local.index, [])
        active   = [state.active_loans[lid] for lid in existing
                    if lid in state.active_loans]
        if active and emit:
            kinds = ["mutable" if l.kind == BorrowKind.Mutable else "shared"
                     for l in active]
            self.diag.error(
                "E0041",
                f"Cannot assign to `{local.name or local.index}` while borrowed as {kinds[0]}",
                hints=["mutation is not allowed while a borrow is active"]
            )

    def _check_move(self, local: Local, state: BlockState, emit: bool):
        idx   = local.index
        ms = state.move_state.get(idx, MoveState.Moved)
        if ms == MoveState.Moved:
            if emit:
                self.diag.error(
                    "E0040",
                    f"Use of moved value `{local.name or idx}`"
                )
        else:
            # Non-Copy types are moved on function call
            state.move_state[idx] = MoveState.Moved

    def _retire_loans_on(self, local_idx: int, state: BlockState):
        for lid in state.loans_on.get(local_idx, []):
            state.active_loans.pop(lid, None)
        state.loans_on[local_idx] = []
        if state.move_state.get(local_idx) == MoveState.Borrowed:
            state.move_state[local_idx] = MoveState.Owned

    def _renumber_blocks(self):
        """Assign unique sequential IDs to all blocks.

        The MIR lowerer may produce duplicate block IDs (e.g. two blocks
        with id=0). This breaks any analysis keyed on bb.id. We renumber
        all blocks 0..N-1 in list order and update Goto/Branch int targets
        to match the new IDs.
        """
        # Map old (python id) -> new sequential index
        new_id = {}   # id(bb_obj) -> new_index
        for idx, bb in enumerate(self.fn.blocks):
            new_id[id(bb)] = idx

        # Build old_int_id -> list of block python-ids, before renumbering
        old_id_to_objs = {}   # old bb.id -> [id(bb), ...]
        for bb in self.fn.blocks:
            old_id_to_objs.setdefault(bb.id, []).append(id(bb))

        # Now renumber
        for bb in self.fn.blocks:
            bb.id = new_id[id(bb)]

        # Fix Goto/Branch int-based targets
        for bb in self.fn.blocks:
            term = bb.terminator
            if term is None:
                continue
            if isinstance(term, Goto):
                candidates = old_id_to_objs.get(term.target, [])
                if candidates:
                    for cand in candidates:
                        if new_id.get(cand) != bb.id:
                            term.target = new_id[cand]
                            break
                    else:
                        term.target = new_id[candidates[0]]
            elif isinstance(term, Branch):
                for attr in ('true_target', 'false_target'):
                    old_t = getattr(term, attr)
                    candidates = old_id_to_objs.get(old_t, [])
                    if candidates:
                        for cand in candidates:
                            if new_id.get(cand) != bb.id:
                                setattr(term, attr, new_id[cand])
                                break
                        else:
                            setattr(term, attr, new_id[candidates[0]])
