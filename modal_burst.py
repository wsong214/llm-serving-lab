"""Run the matched long-prompt burst experiment on one Modal T4 GPU."""

import io
from pathlib import Path
import zipfile

import modal


app = modal.App("llm-serving-lab-burst")
repo_dir = Path(__file__).resolve().parent

# FlashInfer compiles kernels at startup and needs nvcc and a host compiler.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .run_commands("nvcc --version", "g++ --version")
    .add_local_file(repo_dir / "requirements.txt", "/opt/serving-lab/requirements.txt", copy=True)
    .add_local_file(repo_dir / "requirements-gpu.txt", "/opt/serving-lab/requirements-gpu.txt", copy=True)
    .run_commands("python -m pip install -r /opt/serving-lab/requirements-gpu.txt")
    .add_local_python_source("benchmark", "workload", "trace_analysis", "sweep_analysis")
)


@app.function(image=image, gpu="T4", timeout=7200, secrets=[modal.Secret.from_name("huggingface-secret")])
def run_burst(requests: int, repeats: int, rate: float, chunked_budget: int) -> tuple[bytes, int]:
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from sweep_analysis import summarize_bursts

    run_root = Path(tempfile.mkdtemp(prefix="serving-lab-"))
    output = run_root / "burst"
    env = {**os.environ, "MPLBACKEND": "Agg"}
    command = [
        sys.executable, "-u", "-m", "benchmark", "--out", str(output),
        "--requests", str(requests), "--repeats", str(repeats), "--rate", str(rate),
        "--workloads", "long_spread", "long_burst", "--chunked-budgets", str(chunked_budget),
    ]
    print("Running matched spread and burst workloads", flush=True)
    completed = subprocess.run(command, env=env)
    exit_code = completed.returncode
    if exit_code == 0:
        try:
            summarize_bursts(output, output, chunked_budget=chunked_budget)
        except Exception as error:
            print(f"Summary failed: {error}", flush=True)
            exit_code = 1

    # Return partial results and logs even when the benchmark exits unsuccessfully.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output.rglob("*") if output.exists() else ():
            if path.is_file():
                archive.write(path, path.relative_to(run_root))
    return buffer.getvalue(), exit_code


@app.local_entrypoint()
def main(
    requests: int = 300,
    repeats: int = 3,
    rate: float = 12.0,
    output: str = "modal-burst-results.zip",
    chunked_budget: int = 1024,
):
    if requests < 20 or requests % 10 or repeats < 1 or rate <= 0:
        raise ValueError("Use a request count of at least 20 divisible by 10 and positive repeats and rate")
    if chunked_budget < 32:
        raise ValueError("Use a chunked token budget of at least 32")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; choose a new --output path")
    data, exit_code = run_burst.remote(requests, repeats, rate, chunked_budget)
    with destination.open("xb") as handle:
        handle.write(data)
    print(f"Results and logs saved to {destination}")
    if exit_code:
        raise SystemExit(f"Benchmark did not finish successfully (exit {exit_code}). Inspect the ZIP logs.")
