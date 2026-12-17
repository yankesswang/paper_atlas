"""Run a local lesson and collect the executed statements of run()."""
import ast
import contextlib
import io
import json
import sys
import traceback

EDGES = {"available": 3, "tools": 4, "history_size": 5, "messages": 6,
         "request": 7, "response": 8, "name": 9, "args": 10,
         "session": 12, "concluded": 13}


def locations(tree, lesson=False):
    points = {}
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"), None)
    if not function:
        return points
    for node in ast.walk(function):
        if lesson:
            if not isinstance(node, ast.Assign):
                continue
            target = node.targets[0]
            if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id == "data" and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)):
                inputs = [n.slice.value for n in ast.walk(node.value) if isinstance(n, ast.Subscript)
                          and isinstance(n.value, ast.Name) and n.value.id == "data"
                          and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)]
                points[node.lineno] = (node.end_lineno, target.slice.value, 0, list(dict.fromkeys(inputs)))
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Tuple):
                key = "title" if any(getattr(x, "id", "") == "title" for x in target.elts) else ""
            else:
                key = getattr(target, "id", "")
                if key == "session":  # initial history is part of the starting state
                    continue
            edge = 11 if isinstance(target, ast.Tuple) and key else EDGES.get(key)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) in ("session.append", "session.extend"):
            key, edge = "session", 12
        else:
            continue
        if edge:
            points[node.lineno] = (node.end_lineno, key, edge)
    return points


def replay(source, lesson=False):
    filename = "harness_replay.py"
    output = io.StringIO()
    steps = []
    initial = previous = {}
    pending = None
    size = 0

    def trace(frame, event, arg):
        nonlocal initial, previous, pending, size
        if frame.f_code.co_filename != filename or frame.f_code.co_name != "run":
            return None
        if event not in ("line", "return"):
            return trace
        if pending:
            end, key, edge, *refs = points[pending]
            if pending <= frame.f_lineno <= end and event != "return":
                return trace
            snapshot = json.dumps(frame.f_locals["data"] if lesson else frame.f_locals, default=repr, allow_nan=False, ensure_ascii=False)
            size += len(snapshot)
            if len(steps) >= 200 or size > 4000000:
                raise RuntimeError("超過教學回放上限（200 步或 400 萬字），請檢查迴圈與資料量。")
            state = json.loads(snapshot)
            delta = {k: v for k, v in state.items() if k not in previous or previous[k] != v}
            steps.append(dict(line=pending, end=end, edge=edge, key=key, delta=delta,
                              removed=list(previous.keys() - state.keys()), **({"inputs": refs[0]} if lesson else {})))
            previous = state
            pending = None
        if event == "line" and frame.f_lineno in points:
            if not steps:
                initial = previous = json.loads(json.dumps(frame.f_locals["data"] if lesson else frame.f_locals, default=repr))
            pending = frame.f_lineno
        return trace

    try:
        tree = ast.parse(source, filename)
        points = locations(tree, lesson)
        # Execute the submitted program just as a local script, including its main block.
        program = compile(tree, filename, "exec")
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                sys.settrace(trace)
                exec(program, {"__name__": "__main__"})
            finally:
                sys.settrace(None)
        return dict(initial=initial, steps=steps, output=output.getvalue()[:10000])
    except BaseException as exc:
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == filename]
        return dict(error=f"{type(exc).__name__}: {exc}", line=getattr(exc, "lineno", None) or (lines[-1] if lines else None),
                    output=output.getvalue()[:10000])
