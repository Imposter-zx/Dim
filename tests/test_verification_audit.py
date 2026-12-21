# tests/test_verification_audit.py — Regression tests for defects found in independent audit

import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dim_lexer import Lexer
from dim_parser import Parser
from dim_semantic import SemanticAnalyzer
from dim_mir_lowering import lower_program
from dim_mir_to_llvm import LLVMGenerator
from dim_borrow_checker import BorrowChecker
from dim_diagnostic import DiagnosticBag
from dim_types import UNIT, resolve_builtin

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _compile_ir(source: str, name: str = "<audit>") -> str:
    ast = Parser(Lexer(source, name).tokenize(), source, name).parse_program()
    sem = SemanticAnalyzer(source, name)
    assert sem.analyze(ast), f"Semantic errors: {[str(d) for d in sem.diag._diags]}"
    mod = lower_program(ast)
    return LLVMGenerator("windows" if os.name == "nt" else "linux").generate(mod)


class TestLLVMIRValidityRegressions:
    def test_unit_lowercase_resolves_to_UNIT(self):
        assert resolve_builtin("unit") == UNIT

    def test_no_duplicate_declare_and_define(self):
        ir = _compile_ir("fn add(a: i32, b: i32) -> i32:\n    return a + b\nfn main() -> i32:\n    return add(1, 2)\n")
        declared = set(re.findall(r"^declare\s+\S+\s+@(\w+)\(", ir, re.M))
        defined = set(re.findall(r"^define\s+\S+\s+@(\w+)\(", ir, re.M))
        assert not (declared & defined), f"Duplicate declare+define: {declared & defined}"

    def test_hello_dim_maps_println_to_runtime(self):
        with open(os.path.join(ROOT_DIR, "tests", "e2e", "hello.dim"), "r", encoding="utf-8") as f:
            src = f.read()
        ir = _compile_ir(src, "hello.dim")
        assert "define void @main()" in ir
        assert "call void @dim_runtime_println_str(ptr @.str.0)" in ir
        assert "@println(" not in ir

    def test_fibonacci_ir_types_and_cfg(self):
        src = (
            "fn fib(n: i32) -> i32:\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
            "fn main() -> i32:\n"
            "    return fib(10)\n"
        )
        ir = _compile_ir(src, "fib.dim")
        assert "alloca i1" in ir
        assert re.search(r"store i1 %_v\d+, ptr %_t0\.slot\.1", ir)
        assert re.search(r"load i1, ptr %_t0\.slot\.1", ir)
        assert "call i32 @fib(i32 %_v" in ir
        assert "bb3:" not in ir


class TestNegativeDiagnosticsRegressions:
    def test_invalid_return_type_rejected(self):
        src = 'fn main() -> i32:\n    return "oops"\n'
        ast = Parser(Lexer(src, "<t>").tokenize(), src, "<t>").parse_program()
        sem = SemanticAnalyzer(src, "<t>")
        assert sem.analyze(ast) is False
        assert any(d.code == "E0030" for d in sem.diag._diags)

    def test_tool_with_non_string_permission_does_not_crash(self):
        src = '@tool(permissions=["FakeCap"])\nfn t() -> unit:\n    return none\n'
        ast = Parser(Lexer(src, "<t>").tokenize(), src, "<t>").parse_program()
        sem = SemanticAnalyzer(src, "<t>")
        sem.analyze(ast)  # must not raise AttributeError

    def test_taint_sink_emits_warning(self):
        src = 'fn handle() -> unit:\n    let u = input("x")\n    sql_query(u)\n    return none\n'
        ast = Parser(Lexer(src, "<t>").tokenize(), src, "<t>").parse_program()
        sem = SemanticAnalyzer(src, "<t>")
        sem.analyze(ast)
        assert any(d.code == "W0200" for d in sem.diag._diags)

    def test_double_mut_borrow_detected(self):
        src = (
            "fn main() -> i32:\n"
            "    let mut x = 1\n"
            "    let a = &mut x\n"
            "    let b = &mut x\n"
            "    return x\n"
        )
        ast = Parser(Lexer(src, "<t>").tokenize(), src, "<t>").parse_program()
        sem = SemanticAnalyzer(src, "<t>")
        assert sem.analyze(ast) is True
        mod = lower_program(ast)
        codes = []
        for fn in mod.functions:
            d = DiagnosticBag(src, "<t>")
            BorrowChecker(fn, d).check()
            codes.extend(x.code for x in d._diags)
        assert "E0041" in codes

    def test_cli_native_build_exit_code_honest(self, tmp_path):
        out_ll = str(tmp_path / "hello.ll")
        res = subprocess.run(
            [sys.executable, "dim_cli.py", "build", "--native", "tests/e2e/hello.dim", "-o", out_ll],
            cwd=ROOT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if shutil.which("llc") and shutil.which("gcc"):
            assert res.returncode == 0
        else:
            assert res.returncode == 1
