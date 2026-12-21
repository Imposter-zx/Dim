# dim_semantic.py — Semantic Analyzer for Dim (v0.2)
#
# Updated to use the new type system (dim_types), structured Diagnostics,
# Token dataclass, and span-annotated AST.
# Orchestrates: name resolution → type checking → (future) MIR lowering

from typing import Dict, List, Optional, Set

from dim_ast import *
from dim_types import Type, FunctionType, UNIT, UnknownType, resolve_builtin
from dim_type_checker import TypeChecker, TypeEnv, Symbol
from dim_diagnostic import DiagnosticBag
from dim_macro import MacroExpander, register_builtin_macros
from dim_security import (
    SecurityPolicy,
    SecurityAttribute,
    SecurityLevel,
    Capability,
)


CAPABILITY_REGISTRY: Dict[str, Set[str]] = {}


class SemanticAnalyzer:
    """
    Top-level semantic analysis pass.
    Wraps the TypeChecker and exposes a simple analyze() interface.
    After analysis, call .diag to inspect errors/warnings.
    """

    KNOWN_CAPABILITIES: Set[str] = {
        "NetRead",
        "NetWrite",
        "FileRead",
        "FileWrite",
        "FileExecute",
        "Crypto",
        "System",
        "Process",
        "HttpGet",
        "HttpPost",
        "SqlQuery",
        "EnvRead",
    }

    def __init__(
        self, source: str = "", filename: str = "<stdin>", module_resolver=None
    ):
        self.source = source
        self.filename = filename
        self.module_resolver = module_resolver
        self.tc = TypeChecker(source, filename, module_resolver)
        self.diag = self.tc.diag
        self._tools: Dict[str, ToolDecorator] = {}
        self._capability_calls: List[tuple] = []
        self.macro_expander = MacroExpander()
        register_builtin_macros(self.macro_expander)
        self.security = SecurityPolicy()

    def analyze(self, program: Program) -> bool:
        program.statements = self.macro_expander.expand_program(program.statements)
        self._register_tools(program)
        self._validate_capabilities(program)
        self._run_security_analysis(program)
        self.tc.check_program(program)
        return not self.diag.has_errors

    def _register_tools(self, program: Program):
        cap_map = {
            "NetRead": Capability.NET_READ,
            "NetWrite": Capability.NET_WRITE,
            "FileRead": Capability.FILE_READ,
            "FileWrite": Capability.FILE_WRITE,
            "EnvRead": Capability.ENV_READ,
            "Process": Capability.PROCESS_SPAWN,
            "System": Capability.SYSTEM_CALL,
            "HttpGet": Capability.NET_READ,
            "HttpPost": Capability.NET_WRITE,
        }
        for s in program.statements:
            if isinstance(s, FunctionDef) and s.tool:
                tool = s.tool
                self._tools[s.name] = tool
                granted_caps: Set[Capability] = set()
                for perm in tool.permissions:
                    if not isinstance(perm, str):
                        continue
                    cap = perm.split("(")[0]
                    if cap in cap_map:
                        granted_caps.add(cap_map[cap])
                    if cap not in self.KNOWN_CAPABILITIES:
                        self.diag.warning(
                            "W0100",
                            f"Unknown capability `{cap}` in @tool `{tool.name}`",
                            tool.span,
                        )
                if granted_caps:
                    self.security.capability_checker.add_permission(s.name, granted_caps)

    _TAINT_SINKS: Set[str] = {
        "sql_query",
        "exec_shell",
        "system",
        "eval",
        "render_html",
    }

    def _run_security_analysis(self, program: Program):
        """Lightweight intra-procedural taint analysis for functions."""
        for s in program.statements:
            if isinstance(s, FunctionDef):
                tainted_vars: Dict[str, SecurityAttribute] = {}
                self._scan_security_stmts(s.body, tainted_vars)

    def _scan_security_stmts(
        self, stmts: List[Statement], tainted: Dict[str, SecurityAttribute]
    ):
        for stmt in stmts:
            if isinstance(stmt, LetStmt) and stmt.value is not None:
                attr = self._expr_security(stmt.value, tainted)
                if attr is not None:
                    tainted[stmt.name] = attr
            elif isinstance(stmt, AssignStmt):
                if isinstance(stmt.target, Identifier):
                    attr = self._expr_security(stmt.value, tainted)
                    if attr is not None:
                        tainted[stmt.target.name] = attr
                    else:
                        tainted.pop(stmt.target.name, None)
            elif isinstance(stmt, ExprStmt):
                self._expr_security(stmt.expr, tainted)
            elif isinstance(stmt, ReturnStmt) and stmt.value is not None:
                self._expr_security(stmt.value, tainted)
            elif isinstance(stmt, IfStmt):
                self._scan_security_stmts(stmt.then_branch, dict(tainted))
                for _, body in stmt.elif_branches:
                    self._scan_security_stmts(body, dict(tainted))
                if stmt.else_branch:
                    self._scan_security_stmts(stmt.else_branch, dict(tainted))
            elif isinstance(stmt, WhileStmt):
                self._scan_security_stmts(stmt.body, dict(tainted))
            elif isinstance(stmt, ForStmt):
                self._scan_security_stmts(stmt.body, dict(tainted))

    def _expr_security(
        self, expr: Expression, tainted: Dict[str, SecurityAttribute]
    ) -> Optional[SecurityAttribute]:
        if isinstance(expr, Identifier):
            return tainted.get(expr.name)
        if isinstance(expr, Call) and isinstance(expr.callee, Identifier):
            fn = expr.callee.name
            arg_attrs = [self._expr_security(a, tainted) for a in expr.args]
            if fn in self.security.taint_analyzer.taint_sources:
                return SecurityAttribute(taint_level=SecurityLevel.UNTRUSTED)
            if fn in self.security.taint_analyzer.sanitize_functions:
                base = next((a for a in arg_attrs if a is not None), None)
                if base is not None:
                    sanitized = SecurityAttribute(
                        taint_level=base.taint_level,
                        required_caps=set(base.required_caps),
                        sanitizers_applied=list(base.sanitizers_applied),
                    )
                    return self.security.taint_analyzer.apply_sanitizer(sanitized, fn)
                return SecurityAttribute(taint_level=SecurityLevel.SANITIZED)
            if fn in self._TAINT_SINKS:
                for a in arg_attrs:
                    if a is not None:
                        for msg in self.security.taint_analyzer.check_sink(a, fn):
                            self.diag.warning("W0200", msg, expr.span)
            for a in arg_attrs:
                if a is not None and self.security.taint_analyzer.is_tainted(a):
                    return a
        elif isinstance(expr, BinaryOp):
            left = self._expr_security(expr.left, tainted)
            right = self._expr_security(expr.right, tainted)
            if left is not None and self.security.taint_analyzer.is_tainted(left):
                return left
            if right is not None and self.security.taint_analyzer.is_tainted(right):
                return right
        return None

    def _validate_capabilities(self, program: Program):
        for s in program.statements:
            self._check_stmt_caps(s)

    def _check_stmt_caps(self, stmt: Statement):
        if isinstance(stmt, FunctionDef):
            for s in stmt.body:
                self._check_stmt_caps(s)
            if stmt.tool:
                for perm in stmt.tool.permissions:
                    if not isinstance(perm, str):
                        continue
                    cap = perm.split("(")[0]
                    if cap not in self.KNOWN_CAPABILITIES:
                        self.diag.error(
                            "E0061",
                            f"Unknown capability `{cap}` in @tool decorator",
                            stmt.tool.span,
                            hints=[
                                "Available: "
                                + ", ".join(sorted(self.KNOWN_CAPABILITIES))
                            ],
                        )
        elif isinstance(stmt, IfStmt):
            for s in stmt.then_branch:
                self._check_stmt_caps(s)
            for _, body in stmt.elif_branches:
                for s in body:
                    self._check_stmt_caps(s)
            if stmt.else_branch:
                for s in stmt.else_branch:
                    self._check_stmt_caps(s)
        elif isinstance(stmt, WhileStmt):
            for s in stmt.body:
                self._check_stmt_caps(s)
        elif isinstance(stmt, ForStmt):
            for s in stmt.body:
                self._check_stmt_caps(s)
        elif isinstance(stmt, MatchStmt):
            for arm in stmt.arms:
                for s in arm.body:
                    self._check_stmt_caps(s)

    def report(self, color: bool = True) -> str:
        """Return all collected diagnostics as a formatted string."""
        import io, sys

        buf = io.StringIO()
        old = sys.stderr
        sys.stderr = buf
        self.diag.flush(color=color)
        sys.stderr = old
        return buf.getvalue()


# ── Example / smoke-test when run directly ────────────────────────────────────
if __name__ == "__main__":
    from dim_lexer import Lexer
    from dim_parser import Parser

    CODE = """\
fn add(x: i32, y: i32) -> i32:
    return x + y

fn main():
    let result = add(10, 20)
    let mut counter = 0
    counter = counter + 1
    let bad = unknown_var
"""
    print("=== Dim Semantic Analyzer v0.2 ===")
    print(f"Source:\n{CODE}\n")

    lexer = Lexer(CODE, "test.dim")
    tokens = lexer.tokenize()

    parser = Parser(tokens, CODE, "test.dim")
    ast = parser.parse_program()

    sem = SemanticAnalyzer(CODE, "test.dim")
    ok = sem.analyze(ast)

    print("=== Diagnostics ===")
    sem.diag.flush(color=True)
    print(f"\n=== Analysis {'PASSED' if ok else 'FAILED with errors'} ===")
