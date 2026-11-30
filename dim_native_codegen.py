# dim_native_codegen.py — Native binary generation
import subprocess
import os
import tempfile
from typing import Optional


class NativeCodegen:
    def __init__(self, ll_file: str, output: str = "a.out"):
        self.ll_file = ll_file
        self.output = output

    def compile_to_object(self) -> str:
        fd, obj_file = tempfile.mkstemp(suffix=".o")
        os.close(fd)
        result = subprocess.run(
            ["llc", "-filetype=obj", "-o", obj_file, self.ll_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if result.returncode != 0:
            if os.path.exists(obj_file):
                os.unlink(obj_file)
            raise RuntimeError(f"llc failed: {result.stderr}")
        return obj_file

    def link(self, obj_file: str) -> str:
        runtime_c = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "runtime", "dim_runtime.c"
        )
        cmd = ["gcc", "-o", self.output, obj_file]
        if os.path.exists(runtime_c):
            cmd.extend([runtime_c, "-lm"])
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if os.path.exists(obj_file):
            os.unlink(obj_file)
        if result.returncode != 0:
            raise RuntimeError(f"link failed: {result.stderr}")
        return self.output

    def compile(self) -> Optional[str]:
        try:
            obj_file = self.compile_to_object()
            return self.link(obj_file)
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            print("Install LLVM tools (llc, lld) to generate native binaries")
            return None
        except Exception as e:
            print(f"Native compilation failed: {e}")
            return None


def emit_native(llvm_ir: str, output: str = "a.out") -> Optional[str]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ll", delete=False) as f:
        f.write(llvm_ir)
        ll_file = f.name

    try:
        codegen = NativeCodegen(ll_file, output)
        return codegen.compile()
    finally:
        if os.path.exists(ll_file):
            os.unlink(ll_file)
