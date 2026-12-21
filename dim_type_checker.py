# dim_type_checker.py — Hindley-Milner Type Inference for Dim
from typing import Dict, Optional, List, Tuple, Set, Any
from dataclasses import dataclass, field
from dim_ast import (
    Program,
    Node,
    Statement,
    Expression,
    Literal,
    Identifier,
    BinaryOp,
    UnaryOp,
    Call,
    MethodCall,
    BorrowExpr,
    DerefExpr,
    AwaitExpr,
    ListLiteral,
    TupleLiteral,
    MemberAccess,
    IndexAccess,
    ClosureExpr,
    StructConstruct,
    ExprStmt,
    LetStmt,
    AssignStmt,
    ReturnStmt,
    IfStmt,
    WhileStmt,
    ForStmt,
    MatchStmt,
    MatchArm,
    FunctionDef,
    StructDef,
    EnumDef,
    TraitDef,
    ImplBlock,
    PromptDef,
    Param,
    ModelCall,
    TensorExpr,
    BreakStmt,
    ContinueStmt,
    ImportStmt,
    EnumVariant,
)
from dim_types import (
    Type,
    TypeVar,
    FunctionType,
    TensorType,
    PromptType,
    GenericType,
    StructType,
    EnumType,
    TraitType,
    FutureType,
    UnknownType,
    RefType,
    PrimType,
    I32,
    I64,
    F32,
    F64,
    BOOL,
    STR,
    UNIT,
    BUILTIN_TYPES,
    resolve_builtin,
    numeric_promotion,
)
from dim_diagnostic import DiagnosticBag, Span


@dataclass
class Symbol:
    name: str
    ty: Type
    is_mut: bool = False
    span: Any = None


class TypeEnv:
    def __init__(self, diag: Optional[DiagnosticBag] = None):
        self._scopes: List[Dict[str, Symbol]] = [{}]
        self._substitutions: Dict[str, Type] = {}
        self.diag = diag

    def push(self):
        self._scopes.append({})

    def pop(self):
        self._scopes.pop()

    def define(self, sym: Symbol):
        self._scopes[-1][sym.name] = sym

    def lookup(self, name: str) -> Optional[Symbol]:
        for s in reversed(self._scopes):
            if name in s:
                return s[name]
        return None

    def substitute(self, ty: Type) -> Type:
        seen: Set[str] = set()
        while isinstance(ty, TypeVar) and ty.name in self._substitutions:
            if ty.name in seen:
                break
            seen.add(ty.name)
            ty = self._substitutions[ty.name]
        if isinstance(ty, FunctionType):
            return FunctionType(
                [self.substitute(p) for p in ty.params],
                self.substitute(ty.return_type),
                ty.is_async,
                ty.capabilities,
                ty.generics,
            )
        if isinstance(ty, RefType):
            return RefType(self.substitute(ty.inner), ty.mutable)
        if isinstance(ty, GenericType):
            return GenericType(ty.name, [self.substitute(a) for a in ty.args])
        if isinstance(ty, TensorType):
            return TensorType(self.substitute(ty.dtype), ty.shape)
        if isinstance(ty, FutureType):
            return FutureType(self.substitute(ty.inner))
        return ty

    def unify(self, t1: Type, t2: Type, span: Any = None) -> bool:
        t1 = self.substitute(t1)
        t2 = self.substitute(t2)

        if t1 == t2:
            return True
        if isinstance(t1, UnknownType) or isinstance(t2, UnknownType):
            return True
        if isinstance(t1, TypeVar):
            if self._occurs_in(t1.name, t2):
                if self.diag:
                    self.diag.error("E0031", "Recursive type detected", span)
                return False
            self._substitutions[t1.name] = t2
            return True
        if isinstance(t2, TypeVar):
            return self.unify(t2, t1, span)
        if isinstance(t1, PrimType) and isinstance(t2, PrimType):
            return t1 == t2
        if isinstance(t1, FunctionType) and isinstance(t2, FunctionType):
            if len(t1.params) != len(t2.params):
                if self.diag:
                    self.diag.error("E0032", "Argument count mismatch", span)
                return False
            for p, q in zip(t1.params, t2.params):
                if not self.unify(p, q, span):
                    return False
            return self.unify(t1.return_type, t2.return_type, span)
        if isinstance(t1, GenericType) and isinstance(t2, GenericType):
            if t1.name != t2.name or len(t1.args) != len(t2.args):
                return False
            return all(self.unify(a, b, span) for a, b in zip(t1.args, t2.args))
        if isinstance(t1, StructType) and isinstance(t2, StructType):
            return t1.name == t2.name
        if isinstance(t1, EnumType) and isinstance(t2, EnumType):
            return t1.name == t2.name
        if isinstance(t1, FutureType) and isinstance(t2, FutureType):
            return self.unify(t1.inner, t2.inner, span)
        if isinstance(t1, TensorType) and isinstance(t2, TensorType):
            return self.unify(t1.dtype, t2.dtype, span)
        if isinstance(t1, RefType) and isinstance(t2, RefType):
            if t1.mutable != t2.mutable:
                if self.diag:
                    self.diag.error("E0030", "Reference mutability mismatch", span)
                return False
            return self.unify(t1.inner, t2.inner, span)
        if isinstance(t1, PromptType) and isinstance(t2, PromptType):
            return t1.name == t2.name
        return False

    def _occurs_in(self, var: str, ty: Type) -> bool:
        ty = self.substitute(ty)
        if isinstance(ty, TypeVar):
            return ty.name == var
        if isinstance(ty, FunctionType):
            return any(self._occurs_in(var, p) for p in ty.params) or self._occurs_in(
                var, ty.return_type
            )
        if isinstance(ty, TensorType):
            return self._occurs_in(var, ty.dtype)
        if isinstance(ty, (RefType, FutureType)):
            return self._occurs_in(var, ty.inner)
        if isinstance(ty, GenericType):
            return any(self._occurs_in(var, a) for a in ty.args)
        return False


class TypeChecker:
    def __init__(
        self,
        source: str = "",
        filename: str = "",
        module_resolver=None,
    ):
        self.source = source
        self.filename = filename
        self.diag = DiagnosticBag(source, filename)
        self.env = TypeEnv(self.diag)
        self._module_resolver = module_resolver
        self._current_fn_return: Optional[Type] = None
        self.current_capabilities: Set[str] = set()
        self._var_counter = 0
        for n, ty in BUILTIN_TYPES.items():
            self.env.define(Symbol(n, ty))
        self.env.define(Symbol("model", GenericType("Model", [])))
        self.env.define(Symbol("print", FunctionType([GenericType("T", [])], UNIT)))
        self.env.define(Symbol("len", FunctionType([GenericType("T", [])], I32)))
        self.env.define(
            Symbol("range", FunctionType([I32], GenericType("Iterator", [I32])))
        )
        self.env.define(Symbol("assert", FunctionType([BOOL], UNIT)))
        self.env.define(
            Symbol("panic", FunctionType([GenericType("T", [])], GenericType("T", [])))
        )
        self.env.define(Symbol("abs", FunctionType([I32], I32)))
        self.env.define(Symbol("min", FunctionType([I32, I32], I32)))
        self.env.define(Symbol("max", FunctionType([I32, I32], I32)))
        # Core runtime / stdlib builtins
        _builtin_fns = {
            "println": FunctionType([GenericType("T", [])], UNIT),
            "to_string": FunctionType([GenericType("T", [])], STR),
            "input": FunctionType([STR], STR),
            "read_file": FunctionType([STR], STR),
            "write_file": FunctionType([STR, STR], UNIT),
            "append_file": FunctionType([STR, STR], UNIT),
            "file_exists": FunctionType([STR], BOOL),
            "is_file": FunctionType([STR], BOOL),
            "is_dir": FunctionType([STR], BOOL),
            "file_size": FunctionType([STR], I64),
            "remove_file": FunctionType([STR], UNIT),
            "rename_file": FunctionType([STR, STR], UNIT),
            "copy_file": FunctionType([STR, STR], UNIT),
            "sqrt": FunctionType([F64], F64),
            "pow": FunctionType([F64, F64], F64),
            "sin": FunctionType([F64], F64),
            "cos": FunctionType([F64], F64),
            "tan": FunctionType([F64], F64),
            "floor": FunctionType([F64], F64),
            "ceil": FunctionType([F64], F64),
            "round": FunctionType([F64], F64),
            "log": FunctionType([F64], F64),
            "log10": FunctionType([F64], F64),
            "exp": FunctionType([F64], F64),
            "push": FunctionType([GenericType("T", []), GenericType("U", [])], UNIT),
            "pop": FunctionType([GenericType("T", [])], GenericType("U", [])),
            "sha256": FunctionType([STR], STR),
            "hmac_sha256": FunctionType([STR, STR], STR),
            "base64_encode": FunctionType([STR], STR),
            "base64_decode": FunctionType([STR], STR),
            "json_parse": FunctionType([STR], GenericType("JsonValue", [])),
            "json_stringify": FunctionType([GenericType("T", [])], STR),
            "json_stringify_pretty": FunctionType([GenericType("T", [])], STR),
            "http_get": FunctionType([STR], STR),
        }
        for bname, bty in _builtin_fns.items():
            self.env.define(Symbol(bname, bty))
        self._structs: Dict[str, StructDef] = {}
        self._enums: Dict[str, EnumDef] = {}
        self._traits: Dict[str, TraitDef] = {}
        self._impl_methods: Dict[str, Dict[str, FunctionType]] = {}

    def fresh_var(self) -> TypeVar:
        self._var_counter += 1
        return TypeVar("t" + str(self._var_counter))

    def _subst_generics(self, ty: Type, gen_map: Dict[str, Type]) -> Type:
        if isinstance(ty, GenericType):
            if ty.name in gen_map and not ty.args:
                return gen_map[ty.name]
            return GenericType(
                ty.name, [self._subst_generics(a, gen_map) for a in ty.args]
            )
        if isinstance(ty, TypeVar) and ty.name in gen_map:
            return gen_map[ty.name]
        if isinstance(ty, RefType):
            return RefType(self._subst_generics(ty.inner, gen_map), ty.mutable)
        if isinstance(ty, FutureType):
            return FutureType(self._subst_generics(ty.inner, gen_map))
        if isinstance(ty, FunctionType):
            return FunctionType(
                [self._subst_generics(p, gen_map) for p in ty.params],
                self._subst_generics(ty.return_type, gen_map),
                ty.is_async,
                capabilities=ty.capabilities,
                generics=ty.generics,
            )
        return ty

    def resolve_type(self, ty: Optional[Type]) -> Type:
        if ty is None:
            return self.fresh_var()
        if isinstance(ty, GenericType):
            resolved_args = [self.resolve_type(a) for a in ty.args]
            if ty.name in self._structs:
                sdef = self._structs[ty.name]
                sym = self.env.lookup(ty.name)
                if sym and isinstance(sym.ty, StructType):
                    if not sdef.generics and not resolved_args:
                        return sym.ty
                    if sdef.generics and len(resolved_args) == len(sdef.generics):
                        gmap = dict(zip(sdef.generics, resolved_args))
                        fields = {
                            k: self._subst_generics(self.resolve_type(v), gmap)
                            for k, v in sym.ty.fields.items()
                        }
                        return StructType(ty.name, fields)
            if ty.name in self._enums and not resolved_args:
                sym = self.env.lookup(ty.name)
                if sym and isinstance(sym.ty, EnumType):
                    return sym.ty
            return GenericType(ty.name, resolved_args)
        if isinstance(ty, RefType):
            return RefType(self.resolve_type(ty.inner), ty.mutable)
        if isinstance(ty, FutureType):
            return FutureType(self.resolve_type(ty.inner))
        return ty

    def check_program(self, prog: Program):
        for s in prog.statements:
            if isinstance(s, (StructDef, EnumDef, TraitDef)):
                self._hoist(s)
        for s in prog.statements:
            if isinstance(s, (FunctionDef, PromptDef)):
                self._hoist(s)
            elif isinstance(s, ImplBlock):
                self._hoist_impl(s)
        # Resolve struct field types after all structs/enums are hoisted
        for sname, sdef in self._structs.items():
            sym = self.env.lookup(sname)
            if sym and isinstance(sym.ty, StructType):
                sym.ty.fields = {
                    fname: self.resolve_type(ftype)
                    for fname, ftype, _ in sdef.fields
                }
        for s in prog.statements:
            self.check_stmt(s)

    def _hoist(self, stmt):
        if isinstance(stmt, FunctionDef):
            ps = [self.resolve_type(p.type_ann) for p in stmt.params]
            rt = self.resolve_type(stmt.return_type)
            ty = FunctionType(
                ps,
                rt,
                stmt.is_async,
                capabilities=stmt.capabilities,
                generics=stmt.generics,
            )
            self.env.define(Symbol(stmt.name, ty, span=stmt.span))
            stmt.resolved_fn_type = ty
        elif isinstance(stmt, PromptDef):
            in_ty = self.resolve_type(stmt.input_type)
            out_ty = self.resolve_type(stmt.output_type)
            ty = PromptType(stmt.name, in_ty, out_ty, stmt.deterministic)
            self.env.define(Symbol(stmt.name, ty, span=stmt.span))
        elif isinstance(stmt, StructDef):
            self._structs[stmt.name] = stmt
            fields = {fname: ftype for fname, ftype, _ in stmt.fields}
            self.env.define(Symbol(stmt.name, StructType(stmt.name, fields)))
        elif isinstance(stmt, EnumDef):
            self._enums[stmt.name] = stmt
            variants = {vname: vtypes for vname, vtypes in stmt.variants}
            self.env.define(Symbol(stmt.name, EnumType(stmt.name, variants)))
        elif isinstance(stmt, TraitDef):
            self._traits[stmt.name] = stmt
            method_sigs = {}
            for m in stmt.methods:
                ps = [self.resolve_type(p.type_ann) for p in m.params]
                rt = self.resolve_type(m.return_type)
                method_sigs[m.name] = FunctionType(
                    ps, rt, m.is_async, generics=m.generics
                )
            self.env.define(Symbol(stmt.name, TraitType(stmt.name, method_sigs)))

    def _hoist_impl(self, stmt: ImplBlock):
        methods = self._impl_methods.setdefault(stmt.name, {})
        for m in stmt.methods:
            ps = [self.resolve_type(p.type_ann) for p in m.params]
            rt = self.resolve_type(m.return_type)
            m_ty = FunctionType(
                ps, rt, m.is_async, capabilities=m.capabilities, generics=m.generics
            )
            m.resolved_fn_type = m_ty
            methods[m.name] = m_ty

    def check_stmt(self, stmt: Statement):
        from dim_ast import (
            LetStmt,
            ReturnStmt,
            ExprStmt,
            IfStmt,
            WhileStmt,
            ForStmt,
            AssignStmt,
            BreakStmt,
            ContinueStmt,
            MatchStmt,
            TryStmt,
            ThrowStmt,
            ImportStmt,
        )

        if isinstance(stmt, ImportStmt):
            if self._module_resolver:
                module = self._module_resolver.resolve(stmt, self.source, self.filename)
                if module:
                    for name, exported in module.exports.items():
                        if (
                            isinstance(exported, FunctionDef)
                            and exported.resolved_fn_type
                        ):
                            self.env.define(
                                Symbol(name, exported.resolved_fn_type, span=stmt.span)
                            )
                        elif isinstance(exported, StructDef):
                            self._structs[exported.name] = exported
                        elif isinstance(exported, EnumDef):
                            self._enums[exported.name] = exported
                else:
                    self.diag.error(
                        "E0400",
                        f"Module `{'.'.join(stmt.path)}` not found",
                        stmt.span or Span(0, 0, 0, 0),
                    )

        elif isinstance(stmt, ImplBlock):
            if stmt.trait_name:
                trait_def = self._traits.get(stmt.trait_name)
                if trait_def is None:
                    self.diag.error(
                        "E0020",
                        f"Undefined trait `{stmt.trait_name}` in impl for `{stmt.name}`",
                        stmt.span,
                    )
                else:
                    impl_names = {m.name for m in stmt.methods}
                    for req_m in trait_def.methods:
                        if req_m.name not in impl_names:
                            self.diag.error(
                                "E0035",
                                f"Missing trait method `{req_m.name}` in `impl {stmt.trait_name} for {stmt.name}`",
                                stmt.span,
                            )
            target_sym = self.env.lookup(stmt.name)
            self_ty = target_sym.ty if target_sym else GenericType(stmt.name, [])
            for m in stmt.methods:
                self.env.push()
                old_ret = self._current_fn_return
                old_caps = self.current_capabilities
                m_ty = getattr(m, "resolved_fn_type", None) or FunctionType(
                    [self.resolve_type(p.type_ann) for p in m.params],
                    self.resolve_type(m.return_type),
                )
                self._current_fn_return = m_ty.return_type
                self.current_capabilities = set(m.capabilities)
                self.env.define(Symbol("self", self_ty, is_mut=True, span=m.span))
                for p, ty in zip(m.params, m_ty.params):
                    if p.name != "self":
                        self.env.define(Symbol(p.name, ty, p.is_mut, p.span))
                for s in m.body:
                    self.check_stmt(s)
                self._current_fn_return = old_ret
                self.current_capabilities = old_caps
                self.env.pop()

        elif isinstance(stmt, FunctionDef):
            if stmt.resolved_fn_type is None:
                self._hoist(stmt)
            self.env.push()
            old_ret = self._current_fn_return
            old_caps = self.current_capabilities
            self._current_fn_return = stmt.resolved_fn_type.return_type
            self.current_capabilities = set(stmt.capabilities)
            for p, ty in zip(stmt.params, stmt.resolved_fn_type.params):
                self.env.define(Symbol(p.name, ty, p.is_mut, p.span))
            for s in stmt.body:
                self.check_stmt(s)
            self._current_fn_return = old_ret
            self.current_capabilities = old_caps
            self.env.pop()

        elif isinstance(stmt, TryStmt):
            for s in stmt.body:
                self.check_stmt(s)
            for c in stmt.catches:
                self.env.push()
                self.env.define(
                    Symbol(c.param, GenericType("Error", []), False, c.span)
                )
                for s in c.body:
                    self.check_stmt(s)
                self.env.pop()
            if stmt.finally_body:
                for s in stmt.finally_body:
                    self.check_stmt(s)

        elif isinstance(stmt, ThrowStmt):
            self.infer(stmt.expr)

        elif isinstance(stmt, LetStmt):
            ty = self.infer(stmt.value)
            if stmt.type_ann is not None:
                if not self.env.unify(stmt.type_ann, ty, stmt.span):
                    self.diag.error(
                        "E0030",
                        f"Type mismatch in `let {stmt.name}`: expected `{stmt.type_ann}`, got `{ty}`",
                        stmt.span,
                    )
                ty = self.env.substitute(stmt.type_ann)
            self.env.define(Symbol(stmt.name, ty, stmt.is_mut, stmt.span))

        elif isinstance(stmt, AssignStmt):
            from dim_ast import Identifier

            val_ty = self.infer(stmt.value)
            tgt_ty = (
                self.infer(stmt.target) if isinstance(stmt.target, Expression) else None
            )
            if isinstance(stmt.target, Identifier):
                sym = self.env.lookup(stmt.target.name)
                if sym and not sym.is_mut:
                    self.diag.error(
                        "E0044",
                        f"Cannot assign to immutable binding `{stmt.target.name}`",
                        stmt.target.span,
                        hints=["declare with `let mut` to allow mutation"],
                    )
            if tgt_ty and val_ty != UnknownType():
                if not self.env.unify(tgt_ty, val_ty, stmt.span):
                    self.diag.error(
                        "E0030", f"Cannot assign `{val_ty}` to `{tgt_ty}`", stmt.span
                    )

        elif isinstance(stmt, ReturnStmt):
            if stmt.value:
                ret_ty = self.infer(stmt.value)
                if self._current_fn_return:
                    if not self.env.unify(ret_ty, self._current_fn_return, stmt.span):
                        self.diag.error(
                            "E0030",
                            f"Return type mismatch: expected `{self._current_fn_return}`, got `{ret_ty}`",
                            stmt.span,
                        )

        elif isinstance(stmt, ExprStmt):
            self.infer(stmt.expr)

        elif isinstance(stmt, IfStmt):
            cond_ty = self.infer(stmt.condition)
            self.env.unify(cond_ty, BOOL, stmt.condition.span)
            for s in stmt.then_branch:
                self.check_stmt(s)
            for _, elif_body in stmt.elif_branches:
                for s in elif_body:
                    self.check_stmt(s)
            if stmt.else_branch:
                for s in stmt.else_branch:
                    self.check_stmt(s)

        elif isinstance(stmt, WhileStmt):
            cond_ty = self.infer(stmt.condition)
            self.env.unify(cond_ty, BOOL, stmt.condition.span)
            for s in stmt.body:
                self.check_stmt(s)

        elif isinstance(stmt, ForStmt):
            iter_ty = self.infer(stmt.iterable)
            self.env.define(Symbol(stmt.iterator, I32, span=stmt.span))
            for s in stmt.body:
                self.check_stmt(s)

        elif isinstance(stmt, MatchStmt):
            expr_ty = self.infer(stmt.expr)
            for arm in stmt.arms:
                for s in arm.body:
                    self.check_stmt(s)

    def infer(self, expr: Expression) -> Type:
        ty = self._infer_inner(expr)
        ty = self.env.substitute(ty)
        expr.resolved_type = ty
        return ty

    def _infer_inner(self, expr: Expression) -> Type:
        from dim_ast import (
            Literal,
            Identifier,
            BinaryOp,
            UnaryOp,
            Call,
            MethodCall,
            BorrowExpr,
            DerefExpr,
            AwaitExpr,
            ListLiteral,
            TensorExpr,
            ModelCall,
        )

        if isinstance(expr, Literal):
            if isinstance(expr.value, bool):
                return BOOL
            if isinstance(expr.value, int):
                return I32
            if isinstance(expr.value, float):
                return F32
            if isinstance(expr.value, str):
                return STR
            if expr.value is None:
                return UNIT
            return UnknownType()

        if isinstance(expr, Identifier):
            sym = self.env.lookup(expr.name)
            if sym:
                return sym.ty
            self.diag.error("E0020", f"Undefined variable `{expr.name}`", expr.span)
            return UnknownType()

        if isinstance(expr, BinaryOp):
            lt = self.env.substitute(self.infer(expr.left))
            rt = self.env.substitute(self.infer(expr.right))
            if expr.op in ("and", "or", "&&", "||"):
                self.env.unify(lt, BOOL, expr.left.span)
                self.env.unify(rt, BOOL, expr.right.span)
                return BOOL
            if expr.op in ("==", "!="):
                if not self.env.unify(lt, rt, expr.span):
                    self.diag.error(
                        "E0030", f"Cannot compare `{lt}` and `{rt}`", expr.span
                    )
                return BOOL
            if expr.op == "+" and (lt == STR or rt == STR):
                if lt == STR and rt == STR:
                    return STR
            if isinstance(lt, UnknownType) or isinstance(rt, UnknownType):
                return UnknownType()
            if isinstance(lt, TypeVar) and not isinstance(rt, TypeVar):
                self.env.unify(lt, rt, expr.span)
                lt = self.env.substitute(lt)
            elif isinstance(rt, TypeVar) and not isinstance(lt, TypeVar):
                self.env.unify(rt, lt, expr.span)
                rt = self.env.substitute(rt)
            result = numeric_promotion(lt, rt)
            if result is None:
                self.diag.error(
                    "E0030", f"Cannot apply `{expr.op}` to `{lt}` and `{rt}`", expr.span
                )
                return UnknownType()
            if expr.op in ("<", ">", "<=", ">="):
                return BOOL
            return result

        if isinstance(expr, UnaryOp):
            op_ty = self.infer(expr.operand)
            if expr.op == "not":
                self.env.unify(op_ty, BOOL, expr.span)
                return BOOL
            return op_ty

        if isinstance(expr, Call):
            return self._infer_call(expr)

        if isinstance(expr, MethodCall):
            return self._infer_method_call(expr)

        if isinstance(expr, BorrowExpr):
            inner_ty = self.infer(expr.expr)
            return RefType(inner_ty, expr.mutable)

        if isinstance(expr, DerefExpr):
            inner_ty = self.infer(expr.expr)
            if isinstance(inner_ty, RefType):
                return inner_ty.inner
            self.diag.error("E0030", f"Cannot dereference type `{inner_ty}`", expr.span)
            return UnknownType()

        if isinstance(expr, AwaitExpr):
            inner_ty = self.infer(expr.expr)
            if isinstance(inner_ty, FutureType):
                return inner_ty.inner
            if isinstance(inner_ty, GenericType):
                return UnknownType()
            self.diag.error("E0030", f"Cannot await type `{inner_ty}`", expr.span)
            return UnknownType()

        if isinstance(expr, ListLiteral):
            if expr.elements:
                elem_ty = self.infer(expr.elements[0])
                return TensorType(elem_ty, [len(expr.elements)])
            return TensorType(UnknownType(), [0])

        if isinstance(expr, TensorExpr):
            dtype = resolve_builtin(expr.dtype) or self.fresh_var()
            return TensorType(dtype, expr.shape)

        if isinstance(expr, ModelCall):
            input_ty = self.infer(expr.input)
            return GenericType("Model", [input_ty])

        if isinstance(expr, TupleLiteral):
            if expr.elements:
                elem_tys = [self.infer(e) for e in expr.elements]
                return GenericType("tuple", elem_tys)
            return GenericType("tuple", [])

        if isinstance(expr, StructConstruct):
            struct_ty = self.env.lookup(expr.struct_name)
            if struct_ty:
                sty = struct_ty.ty
                if isinstance(sty, StructType) and expr.args:
                    for item in expr.args:
                        if isinstance(item, tuple) and len(item) == 2:
                            fname, fval = item
                            val_ty = self.infer(fval)
                            if fname in sty.fields:
                                expected_ty = sty.fields[fname]
                                if not self.env.unify(expected_ty, val_ty, expr.span):
                                    self.diag.error(
                                        "E0030",
                                        f"Field `{fname}` on `{expr.struct_name}`: expected `{expected_ty}`, got `{val_ty}`",
                                        expr.span,
                                    )
                            else:
                                self.diag.error(
                                    "E0020",
                                    f"Struct `{expr.struct_name}` has no field `{fname}`",
                                    expr.span,
                                )
                return sty
            self.diag.error(
                "E0020", f"Undefined struct `{expr.struct_name}`", expr.span
            )
            return UnknownType()

        if isinstance(expr, EnumVariant):
            enum_def = self._enums.get(expr.enum_name)
            if enum_def:
                found = False
                variant_types = None
                for vname, vtypes in enum_def.variants:
                    if vname == expr.variant_name:
                        found = True
                        variant_types = vtypes
                        break
                if not found:
                    self.diag.error(
                        "E0020",
                        f"Enum `{expr.enum_name}` has no variant `{expr.variant_name}`",
                        expr.span,
                    )
                    return UnknownType()
                if expr.args and variant_types:
                    for arg, expected_ty in zip(expr.args, variant_types):
                        arg_ty = self.infer(arg)
                        self.env.unify(arg_ty, expected_ty, arg.span)
                return EnumType(expr.enum_name, {})
            self.diag.error("E0020", f"Undefined enum `{expr.enum_name}`", expr.span)
            return UnknownType()

        if isinstance(expr, MemberAccess):
            obj_ty = self.env.substitute(self.infer(expr.expr))
            if isinstance(obj_ty, RefType):
                obj_ty = obj_ty.inner
            if isinstance(obj_ty, GenericType) and obj_ty.name in self._structs:
                resolved = self.resolve_type(obj_ty)
                if isinstance(resolved, StructType):
                    obj_ty = resolved
            if isinstance(obj_ty, StructType):
                if expr.member in obj_ty.fields:
                    return obj_ty.fields[expr.member]
                self.diag.error(
                    "E0020",
                    f"Struct `{obj_ty.name}` has no field `{expr.member}`",
                    expr.span,
                )
                return UnknownType()
            elif isinstance(obj_ty, GenericType) and obj_ty.name == "str" or obj_ty == STR:
                if expr.member == "len":
                    return I32
                elif expr.member in ("upper", "lower", "trim", "strip"):
                    return STR
                elif expr.member == "split":
                    return TensorType(STR, [])
            elif isinstance(obj_ty, TensorType):
                if expr.member == "len":
                    return I32
                if expr.member == "shape":
                    return GenericType("tuple", [])
            return self.fresh_var()

        if isinstance(expr, IndexAccess):
            self.infer(expr.expr)
            self.infer(expr.index)
            return self.fresh_var()

        if isinstance(expr, ClosureExpr):
            param_tys = [self.resolve_type(p.type_ann) for p in expr.params]
            ret_ty = self.fresh_var()
            self.env.push()
            for p, ty in zip(expr.params, param_tys):
                self.env.define(Symbol(p.name, ty, p.is_mut, p.span))
            for s in expr.body:
                self.check_stmt(s)
            self.env.pop()
            return FunctionType(param_tys, ret_ty)

        return UnknownType()

    def _infer_call(self, expr: Call) -> Type:
        fn_ty = self.infer(expr.callee)

        if isinstance(fn_ty, FunctionType):
            for cap in fn_ty.capabilities:
                if cap not in self.current_capabilities:
                    self.diag.error(
                        "E0061", f"Missing capability `{cap}` for this call", expr.span
                    )

            # Instantiate generic type parameters with fresh TypeVars per call
            params = fn_ty.params
            ret_ty = fn_ty.return_type
            if fn_ty.generics:
                gen_map = {g: self.fresh_var() for g in fn_ty.generics}
                params = [self._subst_generics(p, gen_map) for p in params]
                ret_ty = self._subst_generics(ret_ty, gen_map)

            if len(params) != len(expr.args):
                self.diag.error(
                    "E0032",
                    f"Expected {len(params)} arguments, got {len(expr.args)}",
                    expr.span,
                )

            for arg, param_ty in zip(expr.args, params):
                arg_ty = self.infer(arg)
                self.env.unify(param_ty, arg_ty, expr.span)

            return self.env.substitute(ret_ty)

        if isinstance(fn_ty, TypeVar):
            ret_ty = self.fresh_var()
            param_tys = [self.infer(a) for a in expr.args]
            self.env.unify(fn_ty, FunctionType(param_tys, ret_ty), expr.span)
            return ret_ty

        self.diag.error("E0021", f"`{expr.callee}` is not callable", expr.span)
        return UnknownType()

    def _infer_method_call(self, expr: MethodCall) -> Type:
        recv_ty = self.env.substitute(self.infer(expr.receiver))

        if isinstance(recv_ty, RefType) and expr.method == "deref":
            return recv_ty.inner

        base_ty = recv_ty.inner if isinstance(recv_ty, RefType) else recv_ty

        if isinstance(base_ty, GenericType) and base_ty.name == "Model":
            if expr.method == "execute":
                if expr.args:
                    p_ty = self.infer(expr.args[0])
                    if isinstance(p_ty, PromptType):
                        return FutureType(p_ty.output_type)
                    return FutureType(self.fresh_var())
                return FutureType(self.fresh_var())

        # Resolve user-defined impl methods
        type_name = getattr(base_ty, "name", None) or getattr(base_ty, "kind", None)
        if type_name and type_name in self._impl_methods:
            m_ty = self._impl_methods[type_name].get(expr.method)
            if m_ty is not None:
                # Filter out leading `self` param if present in method signature
                expected_params = m_ty.params
                if len(expected_params) == len(expr.args) + 1:
                    expected_params = expected_params[1:]
                if len(expected_params) != len(expr.args):
                    self.diag.error(
                        "E0032",
                        f"Method `{type_name}.{expr.method}` expects {len(expected_params)} args, got {len(expr.args)}",
                        expr.span,
                    )
                for arg, p_ty in zip(expr.args, expected_params):
                    self.env.unify(p_ty, self.infer(arg), expr.span)
                return self.env.substitute(m_ty.return_type)

        # Built-in string methods
        if base_ty == STR or (isinstance(base_ty, GenericType) and base_ty.name == "str"):
            for a in expr.args:
                self.infer(a)
            if expr.method == "len":
                return I32
            if expr.method in ("upper", "lower", "trim", "strip", "replace", "to_string"):
                return STR
            if expr.method in ("contains", "starts_with", "ends_with", "is_empty"):
                return BOOL
            if expr.method == "split":
                return TensorType(STR, [])

        # Built-in list / TensorType methods
        if isinstance(base_ty, TensorType) or (isinstance(base_ty, GenericType) and base_ty.name == "list"):
            for a in expr.args:
                self.infer(a)
            if expr.method == "len":
                return I32
            if expr.method in ("push", "append", "clear"):
                return UNIT
            if expr.method == "is_empty":
                return BOOL
            if expr.method == "pop":
                return base_ty.dtype if isinstance(base_ty, TensorType) else self.fresh_var()

        for a in expr.args:
            self.infer(a)
        return UnknownType()
