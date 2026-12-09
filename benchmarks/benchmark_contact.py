"""Compare contact implementations in isolated processes, including peak memory.

Run from the repository root, for example:
    PYTHONPATH=src python benchmarks/benchmark_contact.py --surface Q4 --elements 16 64
    PYTHONPATH=src python benchmarks/benchmark_contact.py --device cuda --surface Q8 --elements 64 256
    PYTHONPATH=src python benchmarks/benchmark_contact.py --grad-mode backward --kind both

CPU: RSS sampled every 1 ms during the first contact call, and growth relative
to fixture RSS. Import/model initialization peaks are excluded. The sampler
does not run during timed repetitions. JSON also includes process lifetime HWM.
CUDA: allocator peak allocated/reserved memory and peak allocated minus live
fixture allocations. CUDA timing synchronizes before and after each call.
The returned COO tensors stay alive until the timed call has completed.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import threading
import time

import torch

# Allow direct script execution; torchfea itself should be installed or on PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks._contact_cases import make_case
from benchmarks._contact_legacy import LegacyContact, LegacyContactSelf
from benchmarks._contact_previous import PreviousContact, PreviousContactSelf
from benchmarks._contact_archive import make_archive_case
from torchfea.model.loads import Contact, ContactSelf


@dataclass(slots=True)
class Measurement:
    implementation: str
    kind: str
    surface: str
    elements_per_side: int
    operation: str
    grad_mode: str
    device: str
    threads: int
    source: str
    contact_count: int
    candidate_pairs: int
    tangent_nnz: int
    output_mib: float
    median_ms: float
    rss_before_mib: float
    peak_rss_mib: float
    operation_peak_rss_mib: float
    rss_growth_mib: float
    cuda_peak_allocated_mib: float | None
    cuda_extra_allocated_mib: float | None
    cuda_peak_reserved_mib: float | None


def _rss_mib() -> float:
    # Linux, matching the remote FE workstation. RSS includes native tensors.
    with open("/proc/self/statm", encoding="ascii") as stream:
        resident_pages = int(stream.read().split()[1])
    return resident_pages * os.sysconf("SC_PAGE_SIZE") / 2**20


class _RSSMonitor:
    """Sample only the first contact call, excluding model initialization HWM."""

    def __init__(self, initial: float) -> None:
        self.peak = initial
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            self.peak = max(self.peak, _rss_mib())
            self.stop_event.wait(.001)

    def __enter__(self) -> _RSSMonitor:
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.peak = max(self.peak, _rss_mib())
        self.stop_event.set()
        self.thread.join()


def _worker(args: argparse.Namespace) -> Measurement:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.set_default_device(args.device)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    if args.model is not None:
        archive = make_archive_case(args.model, args.result, args.implementation, args.pair_batch_size)
        contacts, rgc = archive.contacts, archive.rgc
        surface, element_count = archive.surface_description, archive.elements_per_side
        source = str(args.model)
    else:
        if args.implementation == "legacy":
            classes = (LegacyContact, LegacyContactSelf)
        elif args.implementation == "previous":
            classes = (PreviousContact, PreviousContactSelf)
        else:
            classes = (Contact, ContactSelf)
        cls = classes[args.kind == "self"]
        case = make_case(cls, elements=args.elements[0], surface=args.surface,
                         self_contact=args.kind == "self", gap=args.gap)
        if args.implementation == "optimized":
            case.load.pair_batch_size = args.pair_batch_size
        contacts, rgc = [case.load], case.rgc
        surface, element_count, source = args.surface, args.elements[0], "synthetic"
    if args.grad_mode != "off":
        for q in rgc:
            q.requires_grad_()
        for contact in contacts:
            contact._parameters.requires_grad_()
    cuda = args.device.startswith("cuda")

    def synchronize() -> None:
        if cuda:
            torch.cuda.synchronize()

    def run() -> tuple[torch.Tensor, ...]:
        context = torch.no_grad() if args.grad_mode == "off" else nullcontext()
        with context:
            if args.operation == "energy":
                output = tuple(contact.get_potential_energy(rgc) for contact in contacts)
            else:
                output = tuple(item for contact in contacts
                               for item in contact.get_stiffness(rgc, if_onlyforce=args.operation == "force"))
            if args.grad_mode == "backward":
                values = output if args.operation == "energy" else output[1::2]
                loss = sum(v.square().sum() for v in values)
                if loss.requires_grad:
                    torch.autograd.grad(loss, (*rgc, *(contact._parameters for contact in contacts)), allow_unused=True)
        return output

    # Measure memory starting with the first call, before allocator warmup. Each
    # row is a fresh child process so another algorithm cannot contaminate HWM.
    synchronize()
    rss_before = _rss_mib()
    cuda_before = torch.cuda.memory_allocated() if cuda else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with _RSSMonitor(rss_before) as memory:
        output = run()
        synchronize()
    output_mib = sum(t.numel() * t.element_size() for t in output) / 2**20
    nnz = sum(t.numel() for t in output[3::4]) if args.operation == "tangent" else 0
    del output
    for _ in range(args.warmup):
        output = run()
        synchronize()
        del output
    durations = []
    for _ in range(args.repeat):
        synchronize()
        start = time.perf_counter()
        output = run()
        synchronize()
        durations.append((time.perf_counter() - start) * 1000)
        del output
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return Measurement(
        args.implementation, "archive" if args.model is not None else args.kind,
        surface, element_count, args.operation,
        args.grad_mode, args.device, args.threads, source, len(contacts),
        sum(contact._point_pairs.shape[1] for contact in contacts), nnz,
        output_mib, statistics.median(durations), rss_before, peak_rss, memory.peak,
        max(0., memory.peak - rss_before),
        torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        (torch.cuda.max_memory_allocated() - cuda_before) / 2**20 if cuda else None,
        torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--surface", choices=("T3", "T6", "Q4", "Q8"), default="Q4")
    parser.add_argument("--elements", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--kind", choices=("contact", "self", "both"), default="contact")
    parser.add_argument("--implementation", choices=("legacy", "previous", "optimized", "both", "all"), default="both")
    parser.add_argument("--model", type=Path, help="Benchmark enabled contacts in a saved model")
    parser.add_argument("--result", type=Path, help="Evaluate contacts at this saved result's deformed state")
    parser.add_argument("--gap", type=float, default=.3, help="Synthetic opposing-surface separation; e.g. 2 for inactive candidates")
    parser.add_argument("--operation", choices=("energy", "force", "tangent"), default="tangent")
    parser.add_argument("--grad-mode", choices=("off", "forward", "backward"), default="off")
    parser.add_argument("--pair-batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--json", type=Path, help="Write all measurements and environment metadata")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.model is None) != (args.result is None):
        parser.error("--model and --result must be supplied together")
    if min(*args.elements, args.repeat, args.threads, args.pair_batch_size) < 1 or args.warmup < 0:
        parser.error("elements, repeat, threads and pair-batch-size must be positive; warmup must be nonnegative")
    if args.worker:
        print(json.dumps(asdict(_worker(args))))
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if args.device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(torch.device(args.device))}")
    print(f"PyTorch {torch.__version__}, float64, {args.device}, intra-op threads={args.threads}, "
          f"{args.operation}, grad={args.grad_mode}")
    print("Each row is an isolated process. RSS is sampled during the first call; model initialization is excluded.")
    print("Kind     Elems  Impl         Pairs     Median ms  RSS peak/growth MiB  CUDA peak/extra MiB  Output MiB")
    results = []
    implementations = (("legacy", "previous", "optimized") if args.implementation == "all" else
                       ("legacy", "optimized") if args.implementation == "both" else (args.implementation,))
    kinds = (("contact",) if args.model is not None else
             ("contact", "self") if args.kind == "both" else (args.kind,))
    for kind in kinds:
        for count in ([0] if args.model is not None else args.elements):
            for implementation in implementations:
                command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                           "--device", args.device, "--surface", args.surface, "--elements", str(max(1, count)),
                           "--kind", kind, "--implementation", implementation,
                           "--operation", args.operation, "--grad-mode", args.grad_mode,
                           "--pair-batch-size", str(args.pair_batch_size), "--threads", str(args.threads),
                           "--repeat", str(args.repeat), "--warmup", str(args.warmup), "--gap", str(args.gap)]
                if args.model is not None:
                    command.extend(("--model", str(args.model), "--result", str(args.result)))
                completed = subprocess.run(command, text=True, capture_output=True)
                if completed.returncode:
                    print(f"{kind:8} {count:5} {implementation:10} FAILED (exit {completed.returncode})", flush=True)
                    print(completed.stderr[-4000:], file=sys.stderr)
                    results.append({"kind": kind, "elements_per_side": count, "implementation": implementation,
                                    "error": completed.stderr, "returncode": completed.returncode})
                    continue
                result = json.loads(completed.stdout)
                results.append(result)
                cuda = (f"{result['cuda_peak_allocated_mib']:.1f}/{result['cuda_extra_allocated_mib']:.1f}"
                        if result["cuda_peak_allocated_mib"] is not None else "n/a")
                print(f"{result['kind']:8} {result['elements_per_side']:5} {implementation:10} {result['candidate_pairs']:8,d} "
                      f"{result['median_ms']:12.2f} {result['operation_peak_rss_mib']:9.1f}/{result['rss_growth_mib']:<8.1f} "
                      f"{cuda:>19} {result['output_mib']:11.2f}", flush=True)
    if args.json:
        args.json.write_text(json.dumps({"torch": torch.__version__, "surface": args.surface,
                                        "measurements": results}, indent=2) + "\n", encoding="utf-8")
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
