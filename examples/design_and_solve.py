"""Small end-to-end example; output is written to the chosen directory."""
import argparse
from pathlib import Path

from autooptlib import (
    DesignSpace,
    IOHInstance,
    autoopt,
    load_algorithm,
    make_ioh_problem,
    make_problem,
    save_algorithm,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/example"))
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--suite", choices=("sphere", "bbob", "pbo"), default="sphere")
    parser.add_argument("--function", type=int, default=1, help="BBOB or PBO function ID")
    args = parser.parse_args()
    backend = {"ComponentBackend": "native", "StreamBackend": "batch"} if args.native else {}
    if args.suite == "sphere":
        problem = make_problem(lambda x, _: float((x * x).sum()), bounds=(-5, 5))
        train, test = 8, 12
    else:
        problem = make_ioh_problem(args.suite, args.function)
        dimension = 100 if args.suite == "pbo" else 10
        train = IOHInstance(dimension, instance=1)
        test = IOHInstance(dimension, instance=2)
    search = (
        ("cross_point_one", "search_bit_one", "search_bit_standard")
        if args.suite == "pbo"
        else ("cross_point_one", "search_mu_uniform", "search_de_random")
    )
    space = DesignSpace(
        selection=("choose_tournament", "choose_random"),
        search=search,
        update=("update_greedy", "update_pairwise"),
        max_pathways=2, max_stages=2,
        population_sizes=(10, 20), offspring_sizes=(10, 20),
    )
    algorithms, _ = autoopt(
        Mode="design", Problem=problem, InstanceTrain=[train], InstanceTest=[test],
        DesignSpace=space, ProbN=20, ProbFE=100, AlgN=1, AlgFE=4, AlgRuns=1,
        Seed=2026, OutputDir=args.output / "design", **backend,
    )
    path = args.output / "algorithm.json"
    save_algorithm(algorithms[0], path)
    best, _ = autoopt(
        Mode="solve", Problem=problem, InstanceSolve=[test],
        Algorithm=load_algorithm(path), ProbFE=200, AlgRuns=1,
        Seed=2026, OutputDir=args.output / "solve", **backend,
    )
    print(f"Saved algorithm: {path}")
    print(f"Solved instance groups: {len(best)}")


if __name__ == "__main__":
    main()
