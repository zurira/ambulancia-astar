import sys, pathlib, traceback
BASE = pathlib.Path(r"c:\Users\Zradd\Desktop\ambulancia-astar")
LOG  = BASE / "_gui_run.log"
sys.path.insert(0, str(BASE))

with open(LOG, "w", encoding="utf-8", buffering=1) as f:
    try:
        f.write("Importando gui.app...\n"); f.flush()
        from gui.app import run_app
        f.write("Import OK. Arrancando...\n"); f.flush()
        run_app()
        f.write("Terminado normalmente.\n"); f.flush()
    except Exception:
        f.write("EXCEPCION:\n"); f.flush()
        f.write(traceback.format_exc()); f.flush()
