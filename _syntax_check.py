import ast, pathlib, sys
BASE = pathlib.Path(r"c:\Users\Zradd\Desktop\ambulancia-astar")
LOG  = BASE / "_syntax_check.log"
with open(LOG, "w", encoding="utf-8") as f:
    try:
        src = (BASE / "gui" / "app.py").read_text(encoding="utf-8")
        ast.parse(src)
        f.write("SYNTAX OK\n")
    except SyntaxError as e:
        f.write(f"SYNTAX ERROR line {e.lineno}: {e.msg}\n  {e.text}\n")
    except Exception as e:
        f.write(f"ERROR: {e}\n")
