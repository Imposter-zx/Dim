# dim_mir_to_llvm.py — MIR to LLVM IR Codegen (Opaque Pointer + Alloca/SSA)
from typing import Dict, List, Optional, Any, Tuple, Set
from dim_mir import (
    MIRModule,
    MIRFunction,
    BasicBlock,
    MIRStatement,
    Terminator,
    Assign,
    StorageLive,
    StorageDead,
    Borrow,
    Drop,
    Goto,
    Branch,
    Return,
    Call as MIRCall,
    PromptCall,
    ConstOperand,
    PlaceOperand,
    BorrowOperand,
    UseRValue,
    BinOpRValue,
    UnOpRValue,
    TensorRValue,
    RuntimeCallRValue,
    Operand,
    Local,
    Place,
    Mutability,
    BorrowKind,
)
from dim_types import (
    Type,
    I32,
    I64,
    F32,
    F64,
    BOOL,
    STR,
    UNIT,
    TensorType,
    PromptType,
    GenericType,
    RefType,
    TypeVar,
    UnknownType,
)


STDLIB_RUNTIME_MAP = {
    "print": "dim_runtime_print_i32",
    "println": "dim_runtime_println_str",
    "len": "dim_runtime_str_len",
    "abs": "dim_runtime_abs_i32",
    "min": "dim_runtime_min_i32",
    "max": "dim_runtime_max_i32",
    "read_file": "dim_runtime_read_file",
    "write_file": "dim_runtime_write_file",
    "file_exists": "dim_runtime_file_exists",
    "str_upper": "dim_runtime_str_to_upper",
    "str_lower": "dim_runtime_str_to_lower",
    "str_trim": "dim_runtime_str_trim",
    "str_concat": "dim_runtime_str_concat",
}


PLATFORM_TRIPLES = {
    "linux": 'target triple = "x86_64-pc-linux-gnu"',
    "windows": 'target triple = "x86_64-pc-windows-msvc"',
    "macos": 'target triple = "x86_64-apple-darwin"',
    "macosx": 'target triple = "x86_64-apple-macosx"',
    "wasm32": 'target triple = "wasm32-unknown-unknown"',
    "wasm64": 'target triple = "wasm64-unknown-unknown"',
}

PLATFORM_DATALAYOUTS = {
    "linux": 'target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"',
    "windows": 'target datalayout = "e-m:w-i64:64-f80:128-n8:16:32:64-S128"',
    "macos": 'target datalayout = "e-m:o-i64:64-f80:128-n8:16:32:64-S128"',
    "macosx": 'target datalayout = "e-m:o-i64:64-f80:128-n8:16:32:64-S128"',
    "wasm32": 'target datalayout = "e-m:e-p:32:32-i64:64-n32:64-S128"',
    "wasm64": 'target datalayout = "e-m:e-p:64:64-i64:64-n32:64-S128"',
}


class LLVMGenerator:
    def __init__(self, platform: str = "linux"):
        self._output: List[str] = []
        self._globals: List[str] = []
        self._string_pool: Dict[str, str] = {}
        self._local_slots: Dict[int, str] = {}
        self._block_names: Dict[int, str] = {}
        self._tmp_counter = 0
        self._str_counter = 0
        self._current_fn: Optional[MIRFunction] = None
        self.platform = platform
        self.triple = PLATFORM_TRIPLES.get(platform, PLATFORM_TRIPLES["linux"])
        self.datalayout = PLATFORM_DATALAYOUTS.get(
            platform, PLATFORM_DATALAYOUTS["linux"]
        )

    def _fresh_tmp(self) -> str:
        self._tmp_counter += 1
        return f"%_v{self._tmp_counter}"

    def _intern_string(self, value: str) -> str:
        if value in self._string_pool:
            return self._string_pool[value]
        name = f"@.str.{self._str_counter}"
        self._str_counter += 1
        raw = value.encode("utf-8") + b"\x00"
        escaped = "".join(
            chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\{b:02X}"
            for b in raw
        )
        self._globals.append(
            f'{name} = private unnamed_addr constant [{len(raw)} x i8] c"{escaped}", align 1'
        )
        self._string_pool[value] = name
        return name

    def generate(self, module: MIRModule) -> str:
        self._output = []
        self._globals = []
        self._string_pool.clear()
        self._str_counter = 0

        fn_body_lines: List[str] = []
        self._output = fn_body_lines

        for fn in module.functions:
            self._gen_function(fn)

        header = [
            "; Dim-compiled module: " + module.name,
            self.triple,
            self.datalayout,
            "",
            "; Runtime declarations",
            "declare ptr @dim_runtime_prompt_call(ptr, ptr, i1)",
            "declare void @dim_runtime_print_i32(i32)",
            "declare void @dim_runtime_print_i64(i64)",
            "declare void @dim_runtime_print_f32(float)",
            "declare void @dim_runtime_print_f64(double)",
            "declare void @dim_runtime_print_bool(i8)",
            "declare void @dim_runtime_print_str(ptr)",
            "declare void @dim_runtime_println_str(ptr)",
            "declare i32 @dim_runtime_str_len(ptr)",
            "declare ptr @dim_runtime_str_concat(ptr, ptr)",
            "declare ptr @dim_runtime_str_substring(ptr, i32, i32)",
            "declare ptr @dim_runtime_str_to_upper(ptr)",
            "declare ptr @dim_runtime_str_to_lower(ptr)",
            "declare ptr @dim_runtime_str_trim(ptr)",
            "declare ptr @dim_runtime_read_file(ptr)",
            "declare void @dim_runtime_write_file(ptr, ptr)",
            "declare i8 @dim_runtime_file_exists(ptr)",
            "declare ptr @dim_alloc(i64)",
            "declare ptr @dim_alloc_array(i64, i64)",
            "declare void @dim_dealloc(ptr)",
            "declare ptr @dim_realloc(ptr, i64)",
            "declare i32 @dim_runtime_abs_i32(i32)",
            "declare i32 @dim_runtime_min_i32(i32, i32)",
            "declare i32 @dim_runtime_max_i32(i32, i32)",
            "declare double @dim_runtime_sin(double)",
            "declare double @dim_runtime_cos(double)",
            "declare double @dim_runtime_tan(double)",
            "declare double @dim_runtime_sqrt(double)",
            "declare double @dim_runtime_pow(double, double)",
            "declare double @dim_runtime_log(double)",
            "declare double @dim_runtime_log10(double)",
            "declare double @dim_runtime_exp(double)",
            "declare double @dim_runtime_floor(double)",
            "declare double @dim_runtime_ceil(double)",
            "declare double @dim_runtime_round(double)",
            "declare double @dim_runtime_fabs(double)",
            "declare double @dim_runtime_PI()",
            "declare double @dim_runtime_E()",
            "declare i1 @dim_runtime_str_contains(ptr, ptr)",
            "declare i1 @dim_runtime_str_starts_with(ptr, ptr)",
            "declare i1 @dim_runtime_str_ends_with(ptr, ptr)",
            "declare i32 @dim_runtime_str_index_of(ptr, ptr)",
            "declare ptr @dim_runtime_str_replace(ptr, ptr, ptr)",
            "declare i32 @dim_runtime_str_split(ptr, ptr, ptr)",
            "declare ptr @dim_runtime_str_join(ptr, i32, ptr)",
            "declare ptr @dim_runtime_str_repeat(ptr, i32)",
            "declare ptr @dim_alloc_ref(i64)",
            "declare void @dim_inc_ref(ptr)",
            "declare void @dim_dec_ref(ptr)",
            "declare void @dim_gc_register_root(ptr)",
            "declare void @dim_gc_collect()",
            "declare i32 @dim_thread_pool_init(i32)",
            "declare void @dim_thread_pool_submit(ptr, ptr)",
            "declare void @dim_thread_pool_shutdown()",
            "declare ptr @dim_future_new()",
            "declare void @dim_future_await(ptr)",
            "declare void @dim_future_resolve(ptr, ptr)",
            "declare void @dim_runtime_panic(ptr)",
            "",
        ]
        if self._globals:
            header.extend(self._globals)
            header.append("")

        return "\n".join(header + fn_body_lines)

    def _gen_function_decl(self, fn: MIRFunction):
        ret_ll = self._type_to_llvm(fn.return_type)
        params = [self._type_to_llvm(p.ty) for p in fn.params]
        self._output.append(f"declare {ret_ll} @{fn.name}({', '.join(params)})")

    def _gen_function(self, fn: MIRFunction):
        self._current_fn = fn
        self._local_slots.clear()
        self._block_names.clear()
        self._tmp_counter = 0

        for loc in fn.locals:
            base = loc.name or f"local_{loc.index}"
            self._local_slots[loc.index] = f"%{base}.slot.{loc.index}"

        ret_ll = self._type_to_llvm(fn.return_type)
        param_sig: List[str] = []
        param_indices = {p.index for p in fn.params}
        for p in fn.params:
            ll_ty = self._type_to_llvm(p.ty)
            param_sig.append(f"{ll_ty} %arg.{p.index}")

        self._output.append(f"define {ret_ll} @{fn.name}({', '.join(param_sig)}) {{")

        for idx, bb in enumerate(fn.blocks):
            self._block_names[id(bb)] = f"bb{idx}"

        for idx, bb in enumerate(fn.blocks):
            self._output.append(f"bb{idx}:")
            if idx == 0:
                # Emit allocas for all non-void locals in entry block
                for loc in fn.locals:
                    ll_ty = self._type_to_llvm(loc.ty)
                    if ll_ty != "void":
                        slot = self._local_slots[loc.index]
                        self._output.append(f"  {slot} = alloca {ll_ty}")
                        if loc.index in param_indices:
                            self._output.append(
                                f"  store {ll_ty} %arg.{loc.index}, ptr {slot}"
                            )

            for stmt in bb.stmts:
                self._gen_stmt(stmt)

            if bb.terminator:
                self._gen_terminator(bb.terminator, fn.return_type)
            elif fn.return_type in (UNIT, None):
                self._output.append("  ret void")
            else:
                self._output.append(f"  ret {ret_ll} zeroinitializer")

        self._output.append("}")
        self._output.append("")

    def _gen_stmt(self, stmt: MIRStatement):
        if isinstance(stmt, (StorageLive, StorageDead)):
            return

        if isinstance(stmt, Assign):
            dest_llty = self._type_to_llvm(stmt.place.local.ty)
            if dest_llty == "void":
                self._rvalue_to_llvm(stmt.rvalue, dest_llty)
                return
            slot = self._slot_of(stmt.place)
            val, val_llty = self._rvalue_to_llvm(stmt.rvalue, dest_llty)
            if val is not None:
                self._output.append(f"  store {dest_llty} {val}, ptr {slot}")

        elif isinstance(stmt, Borrow):
            dest_slot = self._slot_of(stmt.dest)
            src_slot = self._slot_of(stmt.place)
            self._output.append(f"  store ptr {src_slot}, ptr {dest_slot}")

        elif isinstance(stmt, Drop):
            slot = self._slot_of(stmt.place)
            llty = self._type_to_llvm(stmt.place.local.ty)
            self._output.append(f"  ; drop {slot} ({llty})")

    def _operand_llty(self, op: Any, default: str = "i32") -> str:
        if isinstance(op, PlaceOperand):
            ty = self._type_to_llvm(op.place.local.ty)
            return ty if ty != "void" else default
        if isinstance(op, BorrowOperand):
            return "ptr"
        if isinstance(op, ConstOperand):
            ty = self._type_to_llvm(getattr(op, "ty", None))
            if ty != "void":
                return ty
            if isinstance(op.value, bool):
                return "i1"
            if isinstance(op.value, float):
                return "double"
            if isinstance(op.value, str):
                return "ptr"
        return default

    def _gen_terminator(self, term: Terminator, ret_ty: Any):
        if isinstance(term, Return):
            ret_ll = self._type_to_llvm(ret_ty)
            if term.value and ret_ll != "void":
                val = self._op_to_llvm(term.value, ret_ll)
                self._output.append(f"  ret {ret_ll} {val}")
            else:
                self._output.append("  ret void")

        elif isinstance(term, Goto):
            target = self._block_names.get(term.target, f"bb{term.target}")
            self._output.append(f"  br label %{target}")

        elif isinstance(term, Branch):
            cond = self._op_to_llvm(term.condition, "i1")
            true_t = self._block_names.get(term.true_target, f"bb{term.true_target}")
            false_t = self._block_names.get(term.false_target, f"bb{term.false_target}")
            self._output.append(f"  br i1 {cond}, label %{true_t}, label %{false_t}")

        elif isinstance(term, MIRCall):
            args_parts: List[str] = []
            for a in term.args:
                a_ty = self._operand_llty(a, "i32")
                a_val = self._op_to_llvm(a, a_ty)
                args_parts.append(f"{a_ty} {a_val}")
            call_sig = ", ".join(args_parts)
            callee_str = (
                term.callee
                if isinstance(term.callee, str)
                else self._op_to_llvm(term.callee, "ptr")
            )
            callee_str = STDLIB_RUNTIME_MAP.get(callee_str, callee_str)
            ret_llty = (
                self._type_to_llvm(term.dest.local.ty) if term.dest else "void"
            )
            if term.dest and ret_llty != "void":
                tmp = self._fresh_tmp()
                self._output.append(
                    f"  {tmp} = call {ret_llty} @{callee_str}({call_sig})"
                )
                self._output.append(
                    f"  store {ret_llty} {tmp}, ptr {self._slot_of(term.dest)}"
                )
            else:
                self._output.append(f"  call void @{callee_str}({call_sig})")
            next_t = self._block_names.get(
                id(term.next_block), f"bb{term.next_block.id}"
            )
            self._output.append(f"  br label %{next_t}")

        elif isinstance(term, PromptCall):
            in_ty = self._type_to_llvm(getattr(term.input, "ty", None))
            if in_ty == "void":
                in_ty = "ptr"
            input_val = self._op_to_llvm(term.input, in_ty)
            det = "1" if term.deterministic else "0"
            if term.dest and self._type_to_llvm(term.dest.local.ty) != "void":
                tmp = self._fresh_tmp()
                self._output.append(
                    f"  {tmp} = call ptr @dim_runtime_prompt_call(ptr null, ptr {input_val}, i1 {det})"
                )
                self._output.append(
                    f"  store ptr {tmp}, ptr {self._slot_of(term.dest)}"
                )
            else:
                self._output.append(
                    f"  call ptr @dim_runtime_prompt_call(ptr null, ptr {input_val}, i1 {det})"
                )
            next_t = self._block_names.get(
                id(term.next_block), f"bb{term.next_block.id}"
            )
            self._output.append(f"  br label %{next_t}")

    def _type_to_llvm(self, ty: Any) -> str:
        if ty is None or ty == UNIT:
            return "void"
        if ty == I32:
            return "i32"
        if ty == I64:
            return "i64"
        if ty == F32:
            return "float"
        if ty == F64:
            return "double"
        if ty == BOOL:
            return "i1"
        if ty == STR:
            return "ptr"
        if isinstance(ty, TensorType):
            elem_count = 1
            for d in ty.shape:
                elem_count *= d or 1
            return f"<{elem_count} x float>"
        if isinstance(ty, (PromptType, GenericType, RefType)):
            return "ptr"
        if isinstance(ty, (TypeVar, UnknownType)):
            return "i32"
        return "ptr"

    def _slot_of(self, place: Place) -> str:
        if place.local.index in self._local_slots:
            return self._local_slots[place.local.index]
        name = place.local.name or f"local_{place.local.index}"
        return f"%{name}.slot.{place.local.index}"

    def _op_to_llvm(self, op: Any, expected_llty: str = "i32") -> str:
        if isinstance(op, ConstOperand):
            if op.value is True:
                return "1"
            if op.value is False:
                return "0"
            if op.value is None:
                return "null" if expected_llty == "ptr" else "0"
            if isinstance(op.value, str):
                return self._intern_string(op.value)
            if isinstance(op.value, float):
                return f"{op.value:.6e}"
            if isinstance(op.value, int):
                return str(op.value)
            return "0"
        if isinstance(op, PlaceOperand):
            llty = self._type_to_llvm(op.place.local.ty)
            if llty == "void":
                return "0"
            tmp = self._fresh_tmp()
            slot = self._slot_of(op.place)
            self._output.append(f"  {tmp} = load {llty}, ptr {slot}")
            return tmp
        if isinstance(op, BorrowOperand):
            return self._slot_of(op.place)
        return "0"

    def _rvalue_to_llvm(
        self, rval: Any, expected_llty: str = "i32"
    ) -> Tuple[Optional[str], str]:
        if isinstance(rval, UseRValue):
            llty = self._type_to_llvm(getattr(rval.operand, "ty", None))
            if llty == "void":
                llty = expected_llty
            return self._op_to_llvm(rval.operand, llty), llty

        if isinstance(rval, BinOpRValue):
            llty = self._type_to_llvm(getattr(rval.left, "ty", None))
            if llty == "void":
                llty = expected_llty
            lval = self._op_to_llvm(rval.left, llty)
            rval_str = self._op_to_llvm(rval.right, llty)
            is_float = llty in ("float", "double")
            if is_float:
                fop_map = {
                    "+": f"fadd {llty} {lval}, {rval_str}",
                    "-": f"fsub {llty} {lval}, {rval_str}",
                    "*": f"fmul {llty} {lval}, {rval_str}",
                    "/": f"fdiv {llty} {lval}, {rval_str}",
                    "%": f"frem {llty} {lval}, {rval_str}",
                    "==": f"fcmp oeq {llty} {lval}, {rval_str}",
                    "!=": f"fcmp one {llty} {lval}, {rval_str}",
                    "<": f"fcmp olt {llty} {lval}, {rval_str}",
                    ">": f"fcmp ogt {llty} {lval}, {rval_str}",
                    "<=": f"fcmp ole {llty} {lval}, {rval_str}",
                    ">=": f"fcmp oge {llty} {lval}, {rval_str}",
                }
                instr = fop_map.get(rval.op, f"fadd {llty} {lval}, {rval_str}")
            else:
                iop_map = {
                    "+": f"add {llty} {lval}, {rval_str}",
                    "-": f"sub {llty} {lval}, {rval_str}",
                    "*": f"mul {llty} {lval}, {rval_str}",
                    "/": f"sdiv {llty} {lval}, {rval_str}",
                    "%": f"srem {llty} {lval}, {rval_str}",
                    "==": f"icmp eq {llty} {lval}, {rval_str}",
                    "!=": f"icmp ne {llty} {lval}, {rval_str}",
                    "<": f"icmp slt {llty} {lval}, {rval_str}",
                    ">": f"icmp sgt {llty} {lval}, {rval_str}",
                    "<=": f"icmp sle {llty} {lval}, {rval_str}",
                    ">=": f"icmp sge {llty} {lval}, {rval_str}",
                    "and": f"and i1 {lval}, {rval_str}",
                    "or": f"or i1 {lval}, {rval_str}",
                }
                instr = iop_map.get(rval.op, f"add {llty} {lval}, {rval_str}")
            res_ty = "i1" if rval.op in ("==", "!=", "<", ">", "<=", ">=", "and", "or") else llty
            tmp = self._fresh_tmp()
            self._output.append(f"  {tmp} = {instr}")
            return tmp, res_ty

        if isinstance(rval, UnOpRValue):
            llty = self._type_to_llvm(getattr(rval.operand, "ty", None))
            if llty == "void":
                llty = expected_llty
            val = self._op_to_llvm(rval.operand, llty)
            tmp = self._fresh_tmp()
            if rval.op == "-":
                if llty in ("float", "double"):
                    self._output.append(f"  {tmp} = fneg {llty} {val}")
                else:
                    self._output.append(f"  {tmp} = sub {llty} 0, {val}")
            elif rval.op in ("not", "!"):
                self._output.append(f"  {tmp} = xor i1 {val}, 1")
                llty = "i1"
            else:
                self._output.append(f"  {tmp} = add {llty} {val}, 0")
            return tmp, llty

        if isinstance(rval, TensorRValue):
            elem_count = 1
            for d in rval.shape:
                elem_count *= d or 1
            return "zeroinitializer", f"<{elem_count} x float>"

        if isinstance(rval, RuntimeCallRValue):
            args_parts: List[str] = []
            for a in rval.args:
                a_ty = self._operand_llty(a, "ptr")
                args_parts.append(f"{a_ty} {self._op_to_llvm(a, a_ty)}")
            call_sig = ", ".join(args_parts)
            mapped_name = STDLIB_RUNTIME_MAP.get(rval.func_name, rval.func_name)
            ret_llty = self._type_to_llvm(rval.result_ty)
            if ret_llty == "void":
                self._output.append(f"  call void @{mapped_name}({call_sig})")
                return None, "void"
            tmp = self._fresh_tmp()
            self._output.append(
                f"  {tmp} = call {ret_llty} @{mapped_name}({call_sig})"
            )
            return tmp, ret_llty

        return "zeroinitializer", expected_llty
