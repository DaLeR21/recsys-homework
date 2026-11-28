"""Запустить все ячейки и сохранить ноутбук вместе с настоящими результатами."""

import argparse
import os
from pathlib import Path
import sys
import time

# Один поток делает небольшие матричные операции быстрее и воспроизводимее.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def execute_inplace(notebook, root, output, report_cell):
    """Настоящее выполнение ячеек через IPython без отдельного сервера.

    Этот режим удобен и в ограниченной среде, где запрещены сетевые сокеты.
    Сохраняются stdout, stderr, таблицы, Markdown и PNG графиков.
    """
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    from matplotlib_inline.backend_inline import configure_inline_support

    shell = InteractiveShell.instance()
    configure_inline_support(shell, "inline")
    previous_directory = Path.cwd()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        for i, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            report_cell(cell, i)
            cell.outputs = []
            with capture_output(stdout=True, stderr=True, display=True) as captured:
                result = shell.run_cell(cell.source, store_history=True)
            cell.execution_count = result.execution_count
            if captured.stdout:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
                print(captured.stdout, end="", flush=True)
            if captured.stderr:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
            for rich in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data", data=rich.data,
                                                          metadata=rich.metadata or {}))
            error = result.error_before_exec or result.error_in_exec
            if error:
                cell.outputs.append(nbformat.v4.new_output("error", ename=type(error).__name__,
                                                          evalue=str(error), traceback=[str(error)]))
            nbformat.write(notebook, output)
            if error:
                raise error
        notebook.metadata["execution_engine"] = "IPython in-process; all code cells executed"
    finally:
        os.chdir(previous_directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments.ipynb")
    parser.add_argument("--engine", choices=["inplace", "jupyter"], default="inplace",
                        help="inplace выполняет ячейки без сервера, jupyter использует nbclient")
    parser.add_argument("--transport", choices=["tcp", "ipc"], default="tcp",
                        help="ipc полезен в Linux-среде без доступа к сетевым сокетам")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for variable, dirname in (("JUPYTER_RUNTIME_DIR", "jupyter_runtime"),
                              ("JUPYTER_DATA_DIR", "jupyter_data"),
                              ("JUPYTER_CONFIG_DIR", "jupyter_config"),
                              ("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib")):
        target = root / ".cache" / dirname
        target.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(target))
    notebook = nbformat.read(root / "experiments.ipynb", as_version=4)
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    started = time.perf_counter()

    def report_cell(cell, cell_index, **kwargs):
        if cell.cell_type == "code":
            print(f"Ячейка {cell_index + 1}/{len(notebook.cells)}: {cell.source.splitlines()[0][:100]}", flush=True)

    try:
        if args.engine == "inplace":
            execute_inplace(notebook, root, output, report_cell)
        else:
            manager = KernelManager(kernel_name="python3", transport=args.transport)
            if args.transport == "ipc":
                manager.ip = str(root / ".cache" / "kernel")
            # Kernel запускается тем же интерпретатором, что и этот скрипт.
            manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            client = NotebookClient(notebook, km=manager, timeout=3600,
                                    resources={"metadata": {"path": str(root)}},
                                    on_cell_start=report_cell)
            client.execute()
    finally:
        # При ошибке traceback также остаётся в ноутбуке для диагностики.
        nbformat.write(notebook, output)
    print(f"Сохранено: {output.name}. Время: {time.perf_counter() - started:.1f} с", flush=True)


if __name__ == "__main__":
    main()
