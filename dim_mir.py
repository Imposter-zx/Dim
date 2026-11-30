# dim_mir.py — Mid-Level IR for Dim
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Union, Any
from enum import Enum, auto


class Mutability(Enum):
    Not = auto()
    Mut = auto()


class BorrowKind(Enum):
    Shared = auto()  # &T
    Mutable = auto()  # &mut T


@dataclass
class Local:
    index: int
    name: Optional[str] = None
    ty: Any = None  # dim_types.Type
    mutability: Mutability = Mutability.Not

    def __post_init__(self):
        if not isinstance(self.mutability, Mutability):
            self.mutability = Mutability.Not


@dataclass
class Place:
    local: "Local"
    projection: List[str] = field(default_factory=list)


class Operand:
    pass


@dataclass
class ConstOperand(Operand):
    ty: Any
    value: Any


@dataclass
class PlaceOperand(Operand):
    place: Place


@dataclass
class BorrowOperand(Operand):
    place: Place
    kind: BorrowKind


class RValue:
    pass


@dataclass
class UseRValue(RValue):
    operand: Operand


@dataclass
class BinOpRValue(RValue):
    left: Operand
    op: str
    right: Operand


@dataclass
class UnOpRValue(RValue):
    op: str
    operand: Operand


@dataclass
class TensorRValue(RValue):
    dtype: Any
    shape: List[int]
    op: str = "const"


@dataclass
class RuntimeCallRValue(RValue):
    func_name: str
    args: List[Operand]
    result_ty: Any


class MIRStatement:
    pass


@dataclass
class Assign(MIRStatement):
    place: Place
    rvalue: RValue


@dataclass
class StorageLive(MIRStatement):
    local: Local


@dataclass
class StorageDead(MIRStatement):
    local: Local


@dataclass
class Borrow(MIRStatement):
    dest: Place
    kind: BorrowKind
    place: Place


@dataclass
class Drop(MIRStatement):
    place: Place


class Terminator:
    pass


@dataclass
class Return(Terminator):
    value: Optional[Operand] = None


@dataclass
class Goto(Terminator):
    target: int


@dataclass
class Branch(Terminator):
    condition: Operand
    true_target: int
    false_target: int


@dataclass
class Call(Terminator):
    callee: Any
    args: List[Operand]
    dest: Optional[Place]
    next_block: "BasicBlock"


@dataclass
class PromptCall(Terminator):
    prompt_ref: str
    input: Operand
    dest: Optional[Place]
    next_block: "BasicBlock"
    deterministic: bool = False


@dataclass
class BasicBlock:
    id: int
    stmts: List[MIRStatement] = field(default_factory=list)
    terminator: Optional[Terminator] = None


@dataclass
class MIRFunction:
    name: str
    params: List[Local]
    return_type: Any
    blocks: List[BasicBlock] = field(default_factory=list)
    locals: List[Local] = field(default_factory=list)
    locals_map: Dict[int, Local] = field(default_factory=dict)

    def __post_init__(self):
        self.locals_map = {loc.index: loc for loc in self.locals}

    def pretty(self) -> str:
        lines = [
            f"fn {self.name}({', '.join(p.name or f'%{p.index}' for p in self.params)}) -> {self.return_type}:"
        ]
        for bb in self.blocks:
            lines.append(f"  bb{bb.id}:")
            for s in bb.stmts:
                lines.append(f"    {s}")
            if bb.terminator:
                lines.append(f"    → {bb.terminator}")
        return "\n".join(lines)


@dataclass
class MIRModule:
    name: str
    functions: List[MIRFunction] = field(default_factory=list)


def cfg_liveness(fn: MIRFunction) -> tuple:
    """
    Simple liveness analysis for MIR basic blocks.
    Returns (live_in, live_out) dicts: bb.id (int) -> set of local indices.

    Uses standard backward dataflow:
      - use(bb)  = locals read (operands) in this block
      - def(bb)  = locals written (Assign dest, StorageLive) in this block
      - live_in[bb]  = use[bb] ∪ (live_out[bb] − def[bb])
      - live_out[bb] = ∪ { live_in[succ] : succ ∈ successors(bb) }
    """
    # Build bb.id → BasicBlock index for fast lookup
    block_map = {bb.id: bb for bb in fn.blocks}

    # Compute use/def per block
    use_sets = {}   # type: Dict[int, set]
    def_sets = {}   # type: Dict[int, set]
    for bb in fn.blocks:
        uses = set()   # type: set
        defs = set()   # type: set
        for s in bb.stmts:
            if isinstance(s, StorageLive):
                defs.add(s.local.index)
            elif isinstance(s, StorageDead):
                # Reading the local to drop it counts as a use
                if s.local.index not in defs:
                    uses.add(s.local.index)
            elif isinstance(s, Assign):
                # Uses from rvalue
                _collect_rvalue_uses(s.rvalue, uses, defs)
                # Def of destination
                defs.add(s.place.local.index)
            elif isinstance(s, Borrow):
                # The borrowed place is used
                if s.place.local.index not in defs:
                    uses.add(s.place.local.index)
                # The destination is defined
                defs.add(s.dest.local.index)
            elif isinstance(s, Drop):
                if s.place.local.index not in defs:
                    uses.add(s.place.local.index)
        # Terminator uses
        if bb.terminator:
            _collect_terminator_uses(bb.terminator, uses, defs)
        use_sets[bb.id] = uses
        def_sets[bb.id] = defs

    live_in = {bb.id: set() for bb in fn.blocks}    # type: Dict[int, set]
    live_out = {bb.id: set() for bb in fn.blocks}   # type: Dict[int, set]

    changed = True
    while changed:
        changed = False
        for bb in reversed(fn.blocks):
            # live_out = union of live_in of all successors
            out = set()   # type: set
            for succ_bb in _successors_bb(bb, fn):
                out |= live_in.get(succ_bb.id, set())
            live_out[bb.id] = out

            # live_in = use ∪ (live_out − def)
            inp = use_sets[bb.id] | (live_out[bb.id] - def_sets[bb.id])
            if inp != live_in[bb.id]:
                live_in[bb.id] = inp
                changed = True

    return live_in, live_out


def _collect_operand_uses(op, uses, defs):
    # type: (Operand, set, set) -> None
    """Add local indices referenced by an operand to `uses` (if not already in `defs`)."""
    if isinstance(op, PlaceOperand):
        if op.place.local.index not in defs:
            uses.add(op.place.local.index)
    elif isinstance(op, BorrowOperand):
        if op.place.local.index not in defs:
            uses.add(op.place.local.index)


def _collect_rvalue_uses(rval, uses, defs):
    # type: (RValue, set, set) -> None
    if isinstance(rval, UseRValue):
        _collect_operand_uses(rval.operand, uses, defs)
    elif isinstance(rval, BinOpRValue):
        _collect_operand_uses(rval.left, uses, defs)
        _collect_operand_uses(rval.right, uses, defs)
    elif isinstance(rval, UnOpRValue):
        _collect_operand_uses(rval.operand, uses, defs)
    elif isinstance(rval, RuntimeCallRValue):
        for arg in rval.args:
            _collect_operand_uses(arg, uses, defs)


def _collect_terminator_uses(term, uses, defs):
    # type: (Terminator, set, set) -> None
    if isinstance(term, Return):
        if term.value:
            _collect_operand_uses(term.value, uses, defs)
    elif isinstance(term, Branch):
        _collect_operand_uses(term.condition, uses, defs)
    elif isinstance(term, Call):
        for arg in term.args:
            _collect_operand_uses(arg, uses, defs)
    elif isinstance(term, PromptCall):
        _collect_operand_uses(term.input, uses, defs)


def _successors(bb: BasicBlock, fn: MIRFunction) -> List[int]:
    term = bb.terminator
    if term is None:
        return []
    if isinstance(term, Goto):
        return [term.target]
    if isinstance(term, Branch):
        return [term.true_target, term.false_target]
    if isinstance(term, Return):
        return []
    if isinstance(term, (Call, PromptCall)):
        return [term.next_block.id]


def _successors_bb(bb: BasicBlock, fn: MIRFunction) -> List[BasicBlock]:
    term = bb.terminator
    if term is None:
        return []
    if isinstance(term, Goto):
        for b in fn.blocks:
            if b.id == term.target:
                return [b]
        return []
    if isinstance(term, Branch):
        result = []
        for b in fn.blocks:
            if b.id == term.true_target:
                result.append(b)
            elif b.id == term.false_target:
                result.append(b)
        return result
    if isinstance(term, Return):
        return []
    if isinstance(term, (Call, PromptCall)):
        return [term.next_block]
    return []
    return []
