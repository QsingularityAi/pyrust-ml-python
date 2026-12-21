"""Pyrust 0.1 kernel compiler. Python parses the source but never evaluates it."""

import ast
import ctypes as ct
import math
from dataclasses import dataclass


class CompileError(ValueError):
    pass


def check(ok, node, message):
    if not ok:
        raise CompileError(f"line {getattr(node, 'lineno', 1)}: {message}")


def named(node, name):
    return isinstance(node, ast.Name) and node.id == name


def call(node, name):
    return (
        isinstance(node, ast.Call)
        and named(node.func, name)
        and len(node.args) == 1
        and not node.keywords
    )


def ident(node, name):
    check(
        name.isascii() and name not in ("len", "range"),
        node,
        "use an ASCII identifier other than len or range",
    )
    return name


@dataclass
class Kernel:
    name: str
    types: dict
    output: str
    statements: list

    def explain(self):
        inputs = [k for k, v in self.types.items() if v == "Read[f32]"]
        return (
            f"{self.name} | {', '.join(inputs) or 'no input buffers'} -> {self.output}\n"
            "Verified in loop: one output store per index, f32 arithmetic, "
            "no heap allocation, no foreign calls.\n"
            "Checked at entry: equal lengths and output disjoint from inputs.\n"
            "SIMD depends on the C compiler and target. Inspect the generated assembly."
        )

    def emit(self):
        params, guards = [], []
        length = "n_" + self.output
        buffers = []
        for name, kind in self.types.items():
            if kind == "f32":
                params.append(f"float p_{name}")
                continue
            buffers.append(name)
            qual = "const " if kind == "Read[f32]" else ""
            params.extend([f"{qual}float *p_{name}", f"size_t n_{name}"])
            if name != self.output:
                guards.append(f"if (n_{name} != n) return 1;")
        guards += ["if (!n) return 0;", "if (n > SIZE_MAX / sizeof(float)) return 2;"]
        for b in buffers:
            guards.append(f"if (!p_{b}) return 2;")
        if len(buffers) > 1:
            guards.append(f"uintptr_t dst = (uintptr_t)p_{self.output};")
            for b in buffers:
                if b != self.output:
                    guards += [
                        f"uintptr_t src_{b} = (uintptr_t)p_{b};",
                        f"if ((dst > src_{b} ? dst - src_{b} : src_{b} - dst)"
                        " < n * sizeof(float)) return 3;",
                    ]
        # Only give the optimizer a restrict promise after all overlap checks.
        inner, args = ["size_t n"], ["n"]
        for k, kind in self.types.items():
            if k == self.output:
                inner.append("float *restrict result")
            elif kind == "f32":
                inner.append(f"float p_{k}")
            else:
                inner.append(f"const float *p_{k}")
            args.append(f"p_{k}")
        lines = [
            "#include <stdint.h>",
            "#include <stddef.h>",
            "#include <float.h>",
            "_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24"
            ' && FLT_MAX_EXP==128 && FLT_EVAL_METHOD==0, "requires native binary32 arithmetic");',
            "",
            f"static inline void kernel_body({', '.join(inner)}) {{",
            "    for (size_t idx = 0; idx < n; ++idx) {",
        ]
        lines += ["        " + s for s in self.statements]
        lines += [
            "    }",
            "}",
            "",
            f"int pyr_{self.name}({', '.join(params)}) {{",
            f"    const size_t n = {length};",
        ]
        lines += ["    " + line for line in guards]
        lines += [f"    kernel_body({', '.join(args)});"]
        return "\n".join(lines + ["    return 0;", "}", ""])


def parse(source):
    module = ast.parse(source)
    check(
        len(module.body) == 1 and isinstance(module.body[0], ast.FunctionDef),
        module,
        "expected a single @kernel function",
    )
    fn = module.body[0]
    ident(fn, fn.name)
    check(
        len(fn.decorator_list) == 1 and named(fn.decorator_list[0], "kernel"),
        fn,
        "expected @kernel",
    )
    a = fn.args
    check(
        not (
            a.posonlyargs
            or a.vararg
            or a.kwarg
            or a.kwonlyargs
            or a.defaults
            or fn.returns
            or getattr(fn, "type_params", [])
        ),
        fn,
        "expected simple typed parameters and no return annotation",
    )
    types = {}
    for arg in a.args:
        name = ident(arg, arg.arg)
        check(name not in types, arg, "duplicate parameter")
        kind = ast.unparse(arg.annotation) if arg.annotation else ""
        check(
            kind in ("f32", "Read[f32]", "Write[f32]"),
            arg,
            "expected f32, Read[f32] or Write[f32]",
        )
        types[name] = kind
    outputs = [k for k, v in types.items() if v == "Write[f32]"]
    check(len(outputs) == 1, fn, "expected exactly one Write[f32] parameter")
    out = outputs[0]
    check(
        len(fn.body) == 1 and isinstance(fn.body[0], ast.For),
        fn,
        "expected a single for loop",
    )
    loop = fn.body[0]
    check(
        isinstance(loop.target, ast.Name)
        and loop.target.id not in types
        and not loop.orelse
        and call(loop.iter, "range")
        and call(loop.iter.args[0], "len")
        and named(loop.iter.args[0].args[0], out),
        loop,
        f"expected for i in range(len({out})) with a fresh index",
    )
    index = ident(loop.target, loop.target.id)
    locals_ = set()

    def expr(node):
        if isinstance(node, ast.Name):
            check(
                node.id in locals_ or types.get(node.id) == "f32",
                node,
                f"unknown scalar {node.id}",
            )
            return "p_" + node.id
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            name = node.value.id
            check(types.get(name) == "Read[f32]", node, "can only load from Read[f32]")
            check(
                named(node.slice, index),
                node,
                "only the current index is in bounds by construction",
            )
            return f"p_{name}[idx]"
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            try:
                val = ct.c_float(float(node.value)).value
            except OverflowError:
                val = math.inf
            check(math.isfinite(val), node, "literal outside f32 range")
            return val.hex() + "f"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{expr(node.operand)})"
        ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return f"({expr(node.left)} {ops[type(node.op)]} {expr(node.right)})"
        check(
            False,
            node,
            "only f32 loads, constants, +, -, * and / are allowed in @kernel",
        )

    statements = []
    for stmt in loop.body:
        check(
            isinstance(stmt, ast.Assign) and len(stmt.targets) == 1,
            stmt,
            "expected a scalar binding or output assignment",
        )
        target = stmt.targets[0]
        value = expr(stmt.value)
        if stmt is loop.body[-1]:
            check(
                isinstance(target, ast.Subscript)
                and named(target.value, out)
                and named(target.slice, index),
                stmt,
                f"last statement must write {out}[{index}]",
            )
            statements.append(f"result[idx] = {value};")
        else:
            check(
                isinstance(target, ast.Name)
                and target.id not in types
                and target.id not in locals_
                and target.id != index,
                stmt,
                "expected a fresh scalar binding",
            )
            locals_.add(ident(target, target.id))
            statements.append(f"const float p_{target.id} = {value};")
    return Kernel(fn.name, types, out, statements)


def generate(folder, destination):
    """Build separate verified CPU kernels from the PyRust array sources."""
    units = []
    for source in sorted(folder.glob("*.pyr")):
        kernel = parse(source.read_text())
        if kernel.name != source.stem:
            raise CompileError("kernel and file names must agree")
        units.append(kernel.emit().replace("kernel_body", "body_" + kernel.name))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(units))
