# tests/test_borrow_checker.py — Borrow checker unit tests for Dim
#
# Tests the borrow checker operating on hand-built MIR, exercising:
#   - Copy vs Move type distinction
#   - Worklist-based forward dataflow across branches
#   - Double mutable borrow detection
#   - Use-after-move detection
#   - Dangling borrow detection
#   - Immutable assignment detection
#   - Loan retirement via liveness

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dim_mir import (
    MIRFunction, BasicBlock, Local, Place, Mutability, BorrowKind,
    Assign, StorageLive, StorageDead, Borrow, Drop,
    Goto, Branch, Call, Return,
    UseRValue, PlaceOperand, ConstOperand, BinOpRValue,
)
from dim_types import PrimType, StructType, I32, F64, STR, BOOL, UNIT
from dim_borrow_checker import BorrowChecker, _is_copy_type
from dim_diagnostic import DiagnosticBag


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_diag():
    return DiagnosticBag("", "<test>")


def _run_checker(fn):
    """Run the borrow checker and return the list of error codes."""
    diag = _make_diag()
    checker = BorrowChecker(fn, diag)
    checker.check()
    return [d.code for d in diag._diags if d.severity.name in ("Error", "ERROR")]


def _local(index, name=None, ty=None, mut=False):
    return Local(
        index=index, name=name, ty=ty,
        mutability=Mutability.Mut if mut else Mutability.Not,
    )


def _place(local):
    return Place(local=local, projection=[])


# ---------------------------------------------------------------------------
# Copy-type detection
# ---------------------------------------------------------------------------

class TestCopyType:
    def test_i32_is_copy(self):
        assert _is_copy_type(I32) is True

    def test_f64_is_copy(self):
        assert _is_copy_type(F64) is True

    def test_bool_is_copy(self):
        assert _is_copy_type(BOOL) is True

    def test_str_is_not_copy(self):
        assert _is_copy_type(STR) is False

    def test_struct_is_not_copy(self):
        st = StructType(name="Foo", fields={"x": I32})
        assert _is_copy_type(st) is False

    def test_none_is_not_copy(self):
        assert _is_copy_type(None) is False

    def test_unit_is_copy(self):
        assert _is_copy_type(UNIT) is True


# ---------------------------------------------------------------------------
# Simple linear flow
# ---------------------------------------------------------------------------

class TestLinearFlow:
    def test_no_errors_on_empty_function(self):
        """An empty function with no blocks should produce no errors."""
        fn = MIRFunction(name="empty", params=[], return_type=UNIT,
                         blocks=[], locals=[])
        errors = _run_checker(fn)
        assert errors == []

    def test_owned_read_ok(self):
        """Reading an owned local should produce no errors."""
        x = _local(0, "x", I32, mut=True)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=42))),
        ], terminator=Return(value=PlaceOperand(place=_place(x))))
        fn = MIRFunction(name="f", params=[], return_type=I32,
                         blocks=[bb], locals=[x])
        errors = _run_checker(fn)
        assert errors == []

    def test_use_after_move(self):
        """Using a moved value should produce E0040."""
        x = _local(0, "x", STR)
        y = _local(1, "y", STR, mut=True)
        # Block: StorageLive x, assign x, move x to call, then read x again
        cont_bb = BasicBlock(id=1, stmts=[], terminator=Return())
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            StorageLive(local=y),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=STR, value="hello"))),
        ], terminator=Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont_bb,
        ))
        # In continuation, try to read x
        cont_bb.stmts = [
            Assign(place=_place(y),
                   rvalue=UseRValue(PlaceOperand(place=_place(x)))),
        ]
        cont_bb.terminator = Return()

        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb, cont_bb], locals=[x, y])
        errors = _run_checker(fn)
        assert "E0040" in errors

    def test_copy_type_not_moved(self):
        """Passing an i32 to a call should NOT move it (Copy type)."""
        x = _local(0, "x", I32)
        y = _local(1, "y", I32, mut=True)
        cont_bb = BasicBlock(id=1, stmts=[], terminator=Return())
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            StorageLive(local=y),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=42))),
        ], terminator=Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont_bb,
        ))
        # Continuation: read x again — should be fine since i32 is Copy
        cont_bb.stmts = [
            Assign(place=_place(y),
                   rvalue=UseRValue(PlaceOperand(place=_place(x)))),
        ]
        cont_bb.terminator = Return()

        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb, cont_bb], locals=[x, y])
        errors = _run_checker(fn)
        assert "E0040" not in errors

    def test_immutable_reassign(self):
        """Reassigning an immutable binding should produce E0044."""
        x = _local(0, "x", I32, mut=False)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=1))),
            # Second assignment → error
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=2))),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x])
        errors = _run_checker(fn)
        assert "E0044" in errors


# ---------------------------------------------------------------------------
# Borrow conflicts
# ---------------------------------------------------------------------------

class TestBorrowConflicts:
    def test_double_mut_borrow(self):
        """Two mutable borrows on the same local should produce E0041."""
        x = _local(0, "x", I32, mut=True)
        r1 = _local(1, "r1", I32, mut=True)
        r2 = _local(2, "r2", I32, mut=True)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=5))),
            StorageLive(local=r1),
            Borrow(dest=_place(r1), kind=BorrowKind.Mutable,
                   place=_place(x)),
            StorageLive(local=r2),
            Borrow(dest=_place(r2), kind=BorrowKind.Mutable,
                   place=_place(x)),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x, r1, r2])
        errors = _run_checker(fn)
        assert "E0041" in errors

    def test_shared_then_mut_borrow(self):
        """A mutable borrow while a shared borrow is active → E0041."""
        x = _local(0, "x", I32, mut=True)
        r1 = _local(1, "r1", I32)
        r2 = _local(2, "r2", I32, mut=True)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=5))),
            StorageLive(local=r1),
            Borrow(dest=_place(r1), kind=BorrowKind.Shared,
                   place=_place(x)),
            StorageLive(local=r2),
            Borrow(dest=_place(r2), kind=BorrowKind.Mutable,
                   place=_place(x)),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x, r1, r2])
        errors = _run_checker(fn)
        assert "E0041" in errors

    def test_mut_then_shared_borrow(self):
        """A shared borrow while a mutable borrow is active → E0042."""
        x = _local(0, "x", I32, mut=True)
        r1 = _local(1, "r1", I32, mut=True)
        r2 = _local(2, "r2", I32)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=5))),
            StorageLive(local=r1),
            Borrow(dest=_place(r1), kind=BorrowKind.Mutable,
                   place=_place(x)),
            StorageLive(local=r2),
            Borrow(dest=_place(r2), kind=BorrowKind.Shared,
                   place=_place(x)),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x, r1, r2])
        errors = _run_checker(fn)
        assert "E0042" in errors

    def test_multiple_shared_borrows_ok(self):
        """Multiple shared borrows on the same local should be fine."""
        x = _local(0, "x", I32, mut=True)
        r1 = _local(1, "r1", I32)
        r2 = _local(2, "r2", I32)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=5))),
            StorageLive(local=r1),
            Borrow(dest=_place(r1), kind=BorrowKind.Shared,
                   place=_place(x)),
            StorageLive(local=r2),
            Borrow(dest=_place(r2), kind=BorrowKind.Shared,
                   place=_place(x)),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x, r1, r2])
        errors = _run_checker(fn)
        # No E0041 or E0042
        assert "E0041" not in errors
        assert "E0042" not in errors

    def test_assign_while_borrowed(self):
        """Assigning to a borrowed local should produce E0041."""
        x = _local(0, "x", I32, mut=True)
        r = _local(1, "r", I32)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=5))),
            StorageLive(local=r),
            Borrow(dest=_place(r), kind=BorrowKind.Shared,
                   place=_place(x)),
            # Try to overwrite x while r borrows it
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=99))),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x, r])
        errors = _run_checker(fn)
        assert "E0041" in errors


# ---------------------------------------------------------------------------
# Dangling borrows
# ---------------------------------------------------------------------------

class TestDanglingBorrow:
    def test_drop_while_borrowed(self):
        """Dropping a local while it is borrowed should produce E0043."""
        x = _local(0, "x", I32, mut=True)
        r = _local(1, "r", I32)
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=I32, value=5))),
            StorageLive(local=r),
            Borrow(dest=_place(r), kind=BorrowKind.Shared,
                   place=_place(x)),
            # Drop x while r still borrows it
            StorageDead(local=x),
        ], terminator=Return())
        fn = MIRFunction(name="f", params=[], return_type=UNIT,
                         blocks=[bb], locals=[x, r])
        errors = _run_checker(fn)
        assert "E0043" in errors


# ---------------------------------------------------------------------------
# Branch / CFG join tests
# ---------------------------------------------------------------------------

class TestBranchFlow:
    def test_move_on_one_branch_then_use(self):
        """Moving a value on one branch of an if/else and then using it
        at the join point should produce E0040."""
        x = _local(0, "x", STR)
        y = _local(1, "y", STR, mut=True)
        cond = _local(2, "cond", BOOL)

        # bb0: entry — branch on cond
        # bb1 (true): move x via call
        # bb2 (false): no-op
        # bb3 (join): read x → should error (moved on true path)

        bb3 = BasicBlock(id=3, stmts=[
            Assign(place=_place(y),
                   rvalue=UseRValue(PlaceOperand(place=_place(x)))),
        ], terminator=Return())

        cont_bb1 = BasicBlock(id=4, stmts=[], terminator=Goto(target=3))
        bb1 = BasicBlock(id=1, stmts=[], terminator=Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont_bb1,
        ))

        bb2 = BasicBlock(id=2, stmts=[], terminator=Goto(target=3))

        bb0 = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            StorageLive(local=y),
            StorageLive(local=cond),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=STR, value="hello"))),
            Assign(place=_place(cond),
                   rvalue=UseRValue(ConstOperand(ty=BOOL, value=True))),
        ], terminator=Branch(
            condition=PlaceOperand(place=_place(cond)),
            true_target=1,
            false_target=2,
        ))

        fn = MIRFunction(
            name="f", params=[], return_type=UNIT,
            blocks=[bb0, bb1, bb2, bb3, cont_bb1],
            locals=[x, y, cond],
        )
        errors = _run_checker(fn)
        assert "E0040" in errors

    def test_move_on_both_branches_ok_no_use(self):
        """Moving a value on both branches is fine if it's never used after."""
        x = _local(0, "x", STR)
        y = _local(1, "y", STR, mut=True)
        cond = _local(2, "cond", BOOL)

        bb3 = BasicBlock(id=3, stmts=[], terminator=Return())

        cont1 = BasicBlock(id=4, stmts=[], terminator=Goto(target=3))
        bb1 = BasicBlock(id=1, stmts=[], terminator=Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont1,
        ))

        cont2 = BasicBlock(id=5, stmts=[], terminator=Goto(target=3))
        bb2 = BasicBlock(id=2, stmts=[], terminator=Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont2,
        ))

        bb0 = BasicBlock(id=0, stmts=[
            StorageLive(local=x),
            StorageLive(local=y),
            StorageLive(local=cond),
            Assign(place=_place(x),
                   rvalue=UseRValue(ConstOperand(ty=STR, value="hi"))),
            Assign(place=_place(cond),
                   rvalue=UseRValue(ConstOperand(ty=BOOL, value=True))),
        ], terminator=Branch(
            condition=PlaceOperand(place=_place(cond)),
            true_target=1,
            false_target=2,
        ))

        fn = MIRFunction(
            name="f", params=[], return_type=UNIT,
            blocks=[bb0, bb1, bb2, bb3, cont1, cont2],
            locals=[x, y, cond],
        )
        errors = _run_checker(fn)
        # No use-after-move since x is never read after the join
        assert "E0040" not in errors


# ---------------------------------------------------------------------------
# Param ownership
# ---------------------------------------------------------------------------

class TestParamOwnership:
    def test_param_owned_at_entry(self):
        """Function parameters should be Owned at entry."""
        x = _local(0, "x", I32)
        bb = BasicBlock(id=0, stmts=[], terminator=Return(
            value=PlaceOperand(place=_place(x))
        ))
        fn = MIRFunction(name="f", params=[x], return_type=I32,
                         blocks=[bb], locals=[x])
        errors = _run_checker(fn)
        assert errors == []

    def test_double_move_of_param(self):
        """Moving a non-Copy param twice should produce E0040."""
        x = _local(0, "x", STR)
        y = _local(1, "y", STR, mut=True)
        cont1 = BasicBlock(id=1, stmts=[], terminator=None)
        cont2 = BasicBlock(id=2, stmts=[], terminator=Return())
        bb = BasicBlock(id=0, stmts=[
            StorageLive(local=y),
        ], terminator=Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont1,
        ))
        # Second call consuming x
        cont1.terminator = Call(
            callee="consume",
            args=[PlaceOperand(place=_place(x))],
            dest=_place(y),
            next_block=cont2,
        )
        fn = MIRFunction(name="f", params=[x], return_type=UNIT,
                         blocks=[bb, cont1, cont2], locals=[x, y])
        errors = _run_checker(fn)
        assert "E0040" in errors
