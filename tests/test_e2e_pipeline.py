# tests/test_e2e_pipeline.py — End-to-end compiler, CLI, stdlib, and interpreter tests

import io
import os
import sys
import subprocess
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dim_lexer import Lexer
from dim_parser import Parser
from dim_semantic import SemanticAnalyzer
from dim_mir_lowering import lower_program
from dim_mir_to_llvm import LLVMGenerator
from dim_interpreter import run_interpreter


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _compile_to_llvm(source: str, filename: str = "<e2e>") -> str:
    tokens = Lexer(source, filename).tokenize()
    parser = Parser(tokens, source, filename)
    ast = parser.parse_program()
    assert not parser.diag.has_errors, "Unexpected parse errors"

    sem = SemanticAnalyzer(source, filename)
    ok = sem.analyze(ast)
    assert ok, "Unexpected semantic/type errors"

    module = lower_program(ast)
    gen = LLVMGenerator(platform="windows" if os.name == "nt" else "linux")
    return gen.generate(module)


def _run_dim(source: str) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        run_interpreter(source, "<e2e>")
    return buf.getvalue()


class TestCompilerFrontendDiagnostics:
    def test_type_mismatch_diagnostic(self):
        src = 'fn main() -> i32:\n    let x: i32 = "hello"\n    return x\n'
        tokens = Lexer(src, "<test>").tokenize()
        ast = Parser(tokens, src, "<test>").parse_program()
        sem = SemanticAnalyzer(src, "<test>")
        assert sem.analyze(ast) is False
        codes = [d.code for d in sem.diag._diags]
        assert "E0030" in codes

    def test_undefined_variable_diagnostic(self):
        src = "fn main() -> i32:\n    return does_not_exist\n"
        tokens = Lexer(src, "<test>").tokenize()
        ast = Parser(tokens, src, "<test>").parse_program()
        sem = SemanticAnalyzer(src, "<test>")
        assert sem.analyze(ast) is False
        assert any(d.code == "E0020" for d in sem.diag._diags)

    def test_security_taint_and_sanitizer(self):
        src = (
            "fn handle():\n"
            "    let raw = input(\"name: \")\n"
            "    let clean = escape_sql(raw)\n"
            "    println(clean)\n"
        )
        tokens = Lexer(src, "<test>").tokenize()
        ast = Parser(tokens, src, "<test>").parse_program()
        sem = SemanticAnalyzer(src, "<test>")
        sem.analyze(ast)
        # Sanitized value should not trigger W0200
        assert not any(d.code == "W0200" for d in sem.diag._diags)

    def test_macro_expansion_todo(self):
        src = "fn stub_fn() -> unit:\n    todo()\n"
        tokens = Lexer(src, "<test>").tokenize()
        ast = Parser(tokens, src, "<test>").parse_program()
        sem = SemanticAnalyzer(src, "<test>")
        assert sem.analyze(ast) is True
        # todo() expanded to panic("TODO: not implemented")
        call_node = ast.statements[0].body[0].expr
        assert call_node.callee.name == "panic"


class TestLLVMCodegenE2E:
    def test_fibonacci_to_llvm_ir(self):
        src = (
            "fn fib(n: i32) -> i32:\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n\n"
            "fn main() -> i32:\n"
            "    return fib(10)\n"
        )
        ir = _compile_to_llvm(src)
        assert "define i32 @fib(" in ir
        assert "define i32 @main(" in ir
        assert "alloca i32" in ir
        assert "call i32 @fib(" in ir

    def test_float_operations_in_llvm_ir(self):
        src = (
            "fn calc(a: f64, b: f64) -> f64:\n"
            "    return (a + b) * 2.0\n"
        )
        ir = _compile_to_llvm(src)
        assert "fadd double" in ir
        assert "fmul double" in ir


class TestRealDimApplications:
    def test_app1_hello_world(self):
        out = _run_dim('fn main():\n    println("Hello, Dim!")\n')
        assert "Hello, Dim!" in out

    def test_app2_calculator(self):
        src = (
            "fn add(a: i32, b: i32) -> i32:\n"
            "    return a + b\n"
            "fn mul(a: i32, b: i32) -> i32:\n"
            "    return a * b\n"
            "fn main():\n"
            "    let res = add(10, mul(4, 5))\n"
            "    println(res)\n"
        )
        out = _run_dim(src)
        assert "30" in out

    def test_app3_fibonacci(self):
        src = (
            "fn fib(n: i32) -> i32:\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
            "fn main():\n"
            "    println(fib(8))\n"
        )
        out = _run_dim(src)
        assert "21" in out

    def test_app4_file_io(self, tmp_path):
        fpath = str(tmp_path / "sample.txt").replace("\\", "/")
        src = (
            f'fn main():\n'
            f'    write_file("{fpath}", "dim-file-ok")\n'
            f'    if file_exists("{fpath}"):\n'
            f'        let content = read_file("{fpath}")\n'
            f'        println(content)\n'
        )
        out = _run_dim(src)
        assert "dim-file-ok" in out

    def test_app5_struct_impl_and_match(self):
        src = (
            "struct Point:\n"
            "    x: i32\n"
            "    y: i32\n"
            "impl Point:\n"
            "    fn sum(self) -> i32:\n"
            "        return self.x + self.y\n"
            "fn main():\n"
            "    let p = Point(x: 7, y: 8)\n"
            "    println(p.sum())\n"
            "    match p.x:\n"
            "        7:\n"
            "            println(\"seven\")\n"
            "        _:\n"
            "            println(\"other\")\n"
        )
        out = _run_dim(src)
        assert "15" in out
        assert "seven" in out

    def test_app6_async_and_actor(self):
        src = (
            "async fn compute(x: i32) -> i32:\n"
            "    return x * 3\n"
            "actor Counter:\n"
            "    let count: i32 = 0\n"
            "    receive inc(n: i32) -> i32:\n"
            "        self.count = self.count + n\n"
            "        return self.count\n"
            "fn main():\n"
            "    let v = await compute(7)\n"
            "    println(v)\n"
            "    let c = Counter()\n"
            "    println(c.inc(5))\n"
            "    println(c.inc(4))\n"
        )
        out = _run_dim(src)
        assert "21" in out
        assert "5" in out
        assert "9" in out

    def test_app7_stdlib_crypto_math_json(self):
        src = (
            "import std.math\n"
            "import std.crypto\n"
            "fn main():\n"
            "    println(sqrt(144.0))\n"
            "    let enc = base64_encode(\"dim\")\n"
            "    println(enc)\n"
            "    println(base64_decode(enc))\n"
            "    let h = sha256(\"abc\")\n"
            "    println(h)\n"
        )
        out = _run_dim(src)
        assert "12.0" in out
        assert "ZGlt" in out
        assert "dim" in out
        assert "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" in out


class TestCLICommands:
    def test_cli_check_and_borrow_pass(self):
        for cmd in ("check", "borrow", "mir"):
            res = subprocess.run(
                [sys.executable, "dim_cli.py", cmd, "examples/functions.dim"],
                cwd=ROOT_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            assert res.returncode == 0, f"{cmd} failed: {res.stderr}"

    def test_cli_build_wasm_ir(self, tmp_path):
        import shutil
        out_ll = str(tmp_path / "out.wasm.ll")
        res = subprocess.run(
            [sys.executable, "dim_cli.py", "build", "--wasm", "examples/functions.dim", "-o", out_ll],
            cwd=ROOT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        assert os.path.exists(out_ll)
        with open(out_ll, "r", encoding="utf-8") as f:
            ir = f.read()
        assert "wasm32" in ir
        if shutil.which("clang"):
            assert res.returncode == 0, res.stderr
        else:
            assert res.returncode == 1
            assert "WASM binary generation failed" in res.stderr
