# Dim Programming Language

**Dim** is a next-generation, statically-compiled programming language designed to bridge ergonomic developer experience with systems-level control — with **AI/ML**, **memory safety**, and **security** as first-class language features.

> **Status:** Active Prototype (v0.2 Compiler + Interpreter) — Written in Python. `124/124` pytest tests (Python 3.6.8 & 3.11), `78/78` `dim_tests.py`, and `58/58` C runtime symbols compiled with MSVC 2022. Formal LLVM IR verification, native `.exe` execution, and `.wasm` binaries require installing LLVM/Clang (`winget install --id LLVM.LLVM --exact`). See [`docs/COMPILER_VERIFICATION_REPORT.md`](docs/COMPILER_VERIFICATION_REPORT.md) and [`docs/NATIVE_TOOLCHAIN_VALIDATION.md`](docs/NATIVE_TOOLCHAIN_VALIDATION.md).

---

## Features

| Feature                     | Status                                         |
| --------------------------- | ---------------------------------------------- |
| Tree-Walking Interpreter    | ✅ Working (`dim_interpreter.py`)              |
| REPL                        | ✅ Working (`dim_repl.py`)                     |
| AI `prompt` type            | 🚧 Prototype (`dim_ai.py`, AST + interpreter)  |
| String Interpolation        | ✅ Working (`dim_lexer.py`, `dim_interpreter.py`) |
| `?` Operator (Result)      | ✅ Working (`dim_parser.py`, `dim_interpreter.py`) |
| Primitive Methods           | ✅ Working (`dim_interpreter.py`, `dim_type_checker.py`) |
| VS Code Extension           | 🚧 Prototype (`editors/vscode/`)               |
| Lexer with INDENT/DEDENT    | ✅ Working (`dim_lexer.py`)                    |
| EBNF Grammar                | ✅ Formal spec (`dim_grammar.ebnf`)            |
| Span-annotated AST          | ✅ Working (`dim_ast.py`)                      |
| Algebraic Type System       | ✅ Working (`dim_types.py`)                    |
| Hindley-Milner Type Checker | ✅ Working (`dim_type_checker.py`)             |
| Structured Diagnostics      | ✅ Working (`dim_diagnostic.py`)               |
| Mid-Level IR (MIR / CFG)    | ✅ Working (`dim_mir.py`)                      |
| AST → MIR Lowering          | ✅ Working (`dim_mir_lowering.py`)             |
| Borrow Checker (MIR-level)  | ✅ Dataflow + Copy/Move (`dim_borrow_checker.py`) |
| LLVM IR Codegen             | ✅ Opaque `ptr` + `alloca` SSA (`dim_mir_to_llvm.py`) |
| Module Import Resolution    | ✅ Working (`dim_module_resolver.py`)          |
| First-class `prompt` type   | ✅ AST + type system                           |
| `actor` / message-passing   | 🚧 Parser + AST only                           |
| `@tool` decorator           | ✅ Parser + semantic capability checks         |
| Error handling (try/catch)  | ✅ Parser + type checker + MIR lowering        |
| Closures & lambdas          | ✅ Parser + type checker + MIR lifting         |
| Generics & Traits           | ✅ Type checker + impl/trait conformance       |
| FFI (foreign/use)           | 🚧 Parser + type checker                       |
| Standard library            | 🚧 Partial (`std/*.dim` mostly stubs; C runtime in `runtime/`) |
| WASM compilation            | 🚧 Prototype (`dim_wasm_codegen.py`, not yet wired in CLI) |
| Package Manager             | 🚧 Local prototype (`dim_pkg.py`)              |
| LSP Server                  | 🚧 Prototype (`dim_lsp.py`)                    |
| Debugger                    | 🚧 Prototype (`dim_debugger.py`)               |
| Test Framework              | ✅ Working (`dim_test.py`, `tests/`)           |
| Build System                | ✅ Working (`dim_build.py` — `clang` / `llc`+`gcc` fallback) |
| Macro System                | ✅ AST expansion wired in `dim_semantic.py` (`dim_macro.py`) |
| Security Analysis           | ✅ Taint + capability checks (`dim_security.py`, `dim_semantic.py`) |
| Memory Management (RC + GC) | 🚧 C runtime (`runtime/dim_runtime.c` — 58/58 symbols, Win32/POSIX) |
| Concurrency (Threads/Future)| 🚧 Win32 & POSIX runtime primitives; interpreter `FutureValue` |
| Self-Hosting (`bootstrap/`) | ⚠️ Experimental / incomplete (not self-hosting) |
| Test Suite                  | ✅ 124 pytest tests (`tests/`) / 78 in `dim_tests.py` |

---

## Interactive Demo

Try Dim without installing! Download and open [`dim_language_demo.html`](dim_language_demo.html) in your browser:

- **Hello World** - Run Dim programs
- **REPL** - Interactive console
- **AI Prompt** - Real AI integration
- **VS Code** - Syntax highlighting demo

Or run locally:

```bash
# Run a Dim file
python dim_cli.py run hello.dim

# Start REPL
python dim_repl.py

# Type check
python dim_cli.py check hello.dim
```

---

## Syntax Preview

```dim
# Functions with return types
fn add(x: i32, y: i32) -> i32:
    return x + y

# Ownership — immutable by default, move semantics
fn process(data: Buffer) -> Result[str, Error]:
    let view = &data          # shared borrow
    return Ok(view.to_string())

# Async / Await
async fn fetch(url: String) -> Result[Data, Error]:
    let resp = await http::get(url)
    return parse(resp.body)

# Actors — isolated state via message passing
actor Counter:
    state: i32 = 0
    receive Increment():
        self.state += 1
    receive GetCount() -> i32:
        return self.state

# AI as a first-class type
prompt Classify:
    role system: "You are a text classifier."
    role user:   "Classify: {input}"
    output: ClassLabel

# Pattern matching
fn describe(x: i32) -> str:
    match x:
        0: return "zero"
        n if n > 0: return "positive"
        _: return "negative"

# Generics + Traits
trait Summable[T]:
    fn add(a: T, b: T) -> T

fn generic_sum[T: Summable](a: T, b: T) -> T:
    return T.add(a, b)

# Error handling
fn safe_div(a: i32, b: i32):
    try:
        if b == 0:
            throw Error()
        return a / b
    catch e:
        print("Error!")
    finally:
        cleanup()

# Closures and tuples
fn use_closure():
    let add = |x, y| -> x + y
    let point = (1, 2, 3)
    let len = point.len

# Standard library
fn demo_std():
    let x = abs(-5)
    let m = min(1, 2)
    let mx = max(1, 2)
    let s = sin(3.14159)
    let root = sqrt(144.0)

# Module imports
import std.io
import std.vec
import std.math
import std.str

fn demo_io():
    print("Hello, World!")
    let content = read_file("test.txt")
    if file_exists("test.txt"):
        println("File exists!")

fn demo_vec():
    let arr = [1, 2, 3]
    push(arr, 4)
    let x = pop(arr)

# FFI - call C functions
foreign "libc.so" [
    fn puts(msg: str) -> i32
    fn rand() -> i32
]
```

---

## Compiler Pipeline

```
Source (.dim)
    ↓  dim_lexer.py           — Tokenisation + INDENT/DEDENT
    ↓  dim_parser.py          — AST construction (Pratt + recursive descent)
    ↓  dim_module_resolver.py — Module import resolution
    ↓  dim_type_checker.py    — HM type inference, scope resolution
    ↓  dim_mir_lowering.py   — AST → MIR (SSA Control Flow Graph)
    ↓  dim_borrow_checker.py — Ownership & borrow validation (Polonius)
    ↓  dim_mir_to_llvm.py     — MIR → LLVM IR (x86_64, wasm32, wasm64)
    ↓  clang                  — Native binary / WASM
```

---

## Usage

```bash
# Initialize a new project
dim new myproject
cd myproject

# Build and run
dim run main.dim
dim run main.dim arg1 arg2

# Just type-check
dim check hello.dim

# Print AST
dim parse hello.dim

# Print MIR (SSA/CFG)
dim mir hello.dim

# Run borrow checker
dim borrow hello.dim

# Run full build pipeline
dim build hello.dim

# Run test suite
python dim_cli.py test
python dim_cli.py test --tag lexer   # filter by category
python -m pytest tests/ -v           # full pytest suite (124 tests)
py -3.11 -m pytest tests/ -q         # verify on Python 3.11

# Package manager
dim pkg init mypkg
dim pkg add http 1.0.0
dim pkg remove http
dim pkg install
dim pkg list

# Format code
dim fmt hello.dim

# LSP server (for IDEs)
python dim_lsp.py

# REPL
python dim_repl.py

# Debugger
python dim_debugger.py hello.dim
```

---

## Project Structure

```
dim/                      — Dim source root
├── Compiler Core
│   ├── dim_token.py          — Token and Span definitions
│   ├── dim_lexer.py          — Lexer with INDENT/DEDENT
│   ├── dim_parser.py         — Recursive descent parser
│   ├── dim_ast.py            — AST node definitions
│   ├── dim_types.py          — Type system
│   ├── dim_type_checker.py   — Hindley-Milner type inference
│   ├── dim_semantic.py       — Semantic analysis
│   ├── dim_borrow_checker.py — Borrow checking
│   └── dim_module_resolver.py — Module resolution
├── IR & Codegen
│   ├── dim_mir.py            — Mid-Level IR
│   ├── dim_mir_lowering.py   — AST → MIR lowering
│   ├── dim_mir_to_llvm.py    — MIR → LLVM IR
│   ├── dim_native_codegen.py — Native binary generation
│   └── dim_wasm_codegen.py   — WASM compilation
├── Tools
│   ├── dim_cli.py            — CLI interface
│   ├── dim_diagnostic.py     — Error/warning system
│   ├── dim_lsp.py            — LSP server (IDE support)
│   ├── dim_repl.py           — Interactive REPL
│   ├── dim_debugger.py       — Debugger
│   ├── dim_test.py           — Test framework
│   ├── dim_pkg.py            — Package manager
│   ├── dim_build.py          — Build system
│   ├── dim_formatter.py      — Code formatter
│   └── dim_macro.py         — Macro system
├── Runtime
│   ├── runtime/dim_runtime.c         — C runtime (native)
│   └── runtime/dim_runtime_wasm.c   — C runtime (WASM)
├── Stdlib
│   ├── std/io.dim     — I/O utilities
│   ├── std/vec.dim    — Vector/array utilities
│   ├── std/math.dim   — Math functions
│   ├── std/str.dim    — String utilities
│   ├── std/file.dim   — File I/O
│   ├── std/json.dim   — JSON types & helpers
│   └── std/crypto.dim — Hashing & base64 encoding
├── Tests & Docs
│   ├── dim_tests.py          — 78 compiler & interpreter tests
│   ├── tests/
│   │   ├── test_dim_suite.py          — pytest bridge for dim_tests.py (78 tests)
│   │   ├── test_borrow_checker.py     — 22 MIR borrow checker unit tests
│   │   ├── test_e2e_pipeline.py       — 15 E2E pipeline, CLI & app tests
│   │   ├── test_verification_audit.py — 9 LLVM IR & negative diagnostic regressions
│   │   └── e2e/hello.dim              — End-to-end hello world fixture
│   └── examples/             — Example .dim files
│       ├── functions.dim
│       ├── control_flow.dim
│       ├── ai_tools.dim
│       ├── types.dim
│       ├── ownership.dim
│       ├── traits.dim
│       ├── ffi.dim
│       └── test_example.dim
└── Documentation
    ├── README.md                          — This file
    ├── CHANGELOG.md                       — Version history
    ├── CONTRIBUTING.md                    — Contribution guide
    ├── LICENSE.md                         — MIT License
    ├── COMPILER_INTERNALS.md              — Compiler internals
    ├── QUICK_REFERENCE.md                 — Language quick reference
    ├── dim_specification.md               — Language specification
    ├── docs/COMPILER_VERIFICATION_REPORT.md — Independent audit report
    └── docs/NATIVE_TOOLCHAIN_VALIDATION.md  — Windows toolchain validation report
```

---

## Roadmap

| Phase | Milestone                                                | Status |
| ----- | -------------------------------------------------------- | ------ |
| 0     | Lexer, Parser, AST prototype                             | ✅ Done |
| 1     | Types, MIR, Borrow Checker, Diagnostics                  | ✅ Done |
| 2     | LLVM IR codegen, function calls, @tool parsing            | ✅ Done |
| 3     | Native binaries, WASM, full LLVM backend                  | ✅ Done |
| 4     | Package manager, LSP, REPL, Debugger                      | ✅ Done |
| 5     | AI/LLM engine (typed prompts, model adapters)            | ✅ Done |
| 6     | Security: taint analysis, capability model, contracts   | ✅ Done |
| 7     | Tooling: linter, benchmark, documentation generator       | ✅ Done |
| 8     | Self-hosting (bootstrap/), full stdlib, production parity | 🚧 In Progress |

---

## Design Goals

- **Memory safe** without garbage collection — ownership + borrow checker
- **AI-native** — `prompt` and `model` are language keywords, not library calls
- **Secure by default** — capability-based access, static taint analysis
- **Ergonomic** — Python-like syntax, indentation-based blocks, HM type inference
- **High performance** — compiles to native code via LLVM
- **Web-ready** — WASM compilation for browser/serverless

---

_Dim — where systems programming meets intelligence._