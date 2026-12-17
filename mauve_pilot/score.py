"""Score balanced cached features with the fixed official MAUVE configuration."""
import csv
import inspect
import io
import platform
import statistics
import subprocess
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata

import faiss
import mauve
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_info, threadpool_limits

from common import CFG, OUT, PROJECT, PROTOCOL, atomic_text, checked, digest, effective_packages, load, read_rows, save


def length_summary(rows):
    result = {}
    for key in ("before", "after"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = {"count": len(values), "min": min(values), "median": statistics.median(values),
                       "mean": statistics.mean(values), "max": max(values)} if values else {"count": 0}
    result["truncated"] = sum(r["before"] > r["after"] for r in rows if r["before"] is not None)
    return result


def audit_caches(inputs):
    root = OUT / "features"
    manifest = load(root / "manifest.json")
    checked(root / "environment.json", manifest["environment_sha256"])
    env = load(root / "environment.json")
    assert env["input_manifest_sha256"] == digest(OUT / "input_manifest.json")
    assert env["protocol_sha256"] == digest(PROTOCOL)
    caches = manifest["corpora"]
    assert set(caches) == set(inputs["corpora"]) == {"owt", *(s["id"] for s in CFG["settings"])}
    count = min(c["featurized"] for c in caches.values())
    summary = {}
    for name, cache in caches.items():
        src = inputs["corpora"][name]
        checked(OUT / src["file"], src["sha256"])
        assert cache["binding"]["corpus_sha256"] == src["sha256"]
        assert cache["binding"]["environment_sha256"] == manifest["environment_sha256"]
        assert cache["binding"]["protocol_sha256"] == env["protocol_sha256"]
        checked(OUT / cache["features"], cache["features_sha256"])
        checked(OUT / cache["index"], cache["index_sha256"])
        feats = np.load(OUT / cache["features"], mmap_mode="r", allow_pickle=False)
        assert feats.shape == (cache["featurized"], 1280) and feats.dtype == np.float32 and np.isfinite(feats).all()
        rows = read_rows(OUT / cache["index"])
        assert len(rows) == src["requested"] == cache["requested"]
        assert [r["text_sha256"] for r in rows] == [r["text_sha256"] for r in read_rows(OUT / src["file"])]
        ok = [r for r in rows if r["feature_row"] is not None]
        assert [r["feature_row"] for r in ok] == list(range(len(feats)))
        assert [r["ordinal"] for r in rows] == list(range(len(rows)))
        exclusions = [r for r in rows if r["feature_row"] is None]
        assert all(r["exclusion"] for r in exclusions)
        exclusions += [dict(r, exclusion="count balancing in frozen order") for r in ok[count:]]
        nonempty = sum(r["nonempty"] for r in rows)
        assert nonempty == cache["nonempty"]
        summary[name] = {"requested": len(rows), "nonempty": nonempty, "featurized": len(ok), "scored": count,
                         "empty": len(rows) - nonempty, "failed_nonempty": nonempty - len(ok),
                         "excluded": exclusions, "balance_excluded": len(ok) - count,
                         "duplicate_rows_beyond_first": len(rows) - len({r["text_sha256"] for r in rows}),
                         "scored_under_four_tokens": sum(r["after"] < 4 for r in ok[:count]),
                         "all_gpt2_lengths": length_summary(rows), "scored_gpt2_lengths": length_summary(ok[:count]),
                         "scored_feature_rows_half_open": [0, count]}
    save(OUT / "sample_summary.json", summary)
    return caches, count, summary


def score_pair(job):
    setting, seed, count, p, q, options = job
    threads = CFG["clustering_threads_per_comparison"]
    faiss.omp_set_num_threads(threads)
    with threadpool_limits(limits=threads):
        result = mauve.compute_mauve(p_features=np.load(OUT / p["features"], mmap_mode="r")[:count],
                                     q_features=np.load(OUT / q["features"], mmap_mode="r")[:count],
                                     seed=seed, **options)
    curve = result.divergence_curve
    assert np.isfinite(curve).all() and curve.shape == (options["divergence_curve_discretization_size"] + 2, 2)
    assert 0 <= result.mauve <= 1 and result.num_buckets == options["num_buckets"]
    name = setting["id"]
    data = {"setting": name, "clustering_seed": seed, "scored_per_distribution": count,
            "p_features_sha256": p["features_sha256"], "q_features_sha256": q["features_sha256"],
            "mauve": float(result.mauve), "divergence_curve": curve.tolist(),
            "p_hist": result.p_hist.tolist(), "q_hist": result.q_hist.tolist()}
    save(OUT / "clusters" / f"{name}_seed{seed}.json", data)
    print(f"Completed {name}, clustering seed {seed}", flush=True)
    return data


def write_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buf.getvalue())


def main():
    inputs = load(OUT / "input_manifest.json")
    caches, count, summary = audit_caches(inputs)
    kwargs = dict(CFG["compute_mauve"], featurize_model_name=str(OUT / ("gpt2-large-" + CFG["feature_model"]["revision"])))
    # Bind every argument in the installed API, including the unused text/token alternatives.
    signature = inspect.signature(mauve.compute_mauve)
    resolved = signature.bind(p_features="cached OWT features", q_features="cached setting features",
                              seed=CFG["clustering_seeds"], **kwargs)
    resolved.apply_defaults()
    assert metadata.version("mauve-text") == CFG["mauve_text_version"]
    threads = CFG["clustering_threads_per_comparison"]
    faiss.omp_set_num_threads(threads)
    with threadpool_limits(limits=threads):
        libraries = threadpool_info()
    feature_packages = load(OUT / "features/effective_packages.json")
    scoring_packages = effective_packages()
    for name in ("mauve-text", "torch", "transformers", "tokenizers", "numpy", "scikit-learn", "faiss-cpu"):
        assert scoring_packages[name] == feature_packages[name]
    faiss_defaults = faiss.ClusteringParameters()
    faiss_params = {name: getattr(faiss_defaults, name) for name in (
        "decode_block_size", "frozen_centroids", "int_centroids", "max_points_per_centroid",
        "min_points_per_centroid", "spherical")}
    faiss_params.update(niter=kwargs["kmeans_max_iter"], nredo=kwargs["kmeans_num_redo"], update_index=True,
                        verbose=kwargs["verbose"], seed=[s + 2 for s in CFG["clustering_seeds"]])
    pca_params = PCA(n_components=None, whiten=False).get_params()
    pca_params["random_state"] = [s + 1 for s in CFG["clustering_seeds"]]
    config = {"protocol": CFG, "protocol_sha256": digest(PROTOCOL), "compute_mauve_arguments": dict(resolved.arguments),
              "score_field": "mauve (unsmoothed)", "feature_environment": "features/environment.json",
              "feature_environment_sha256": digest(OUT / "features/environment.json"),
              "feature_effective_packages": feature_packages,
              "transformers_source_commit": subprocess.check_output(
                  ["git", "-C", str(PROJECT / "third_party/transformers"), "rev-parse", "HEAD"], text=True).strip(),
              "feature_manifest_sha256": digest(OUT / "features/manifest.json"),
              "input_manifest_sha256": digest(OUT / "input_manifest.json"), "scored_per_distribution": count,
              "p": "owt", "q": "one pooled generated setting per invocation",
              "clustering": {"joint_order": "vstack([q, p])", "norm": "l2", "PCA": "all joint rows, no whitening",
                             "PCA_parameters": pca_params, "faiss_parameters": faiss_params,
                             "faiss_compile_options": faiss.get_compile_options(),
                             "mixture_weights": "linspace(1e-6, 1-1e-6, 25), plus two endpoints",
                             "threads": threads, "numerical_libraries": libraries},
              "scoring_python": platform.python_version(), "platform": platform.platform(),
              "packages": scoring_packages}
    save(OUT / "resolved_config.json", config)
    jobs = [(s, seed, count, caches["owt"], caches[s["id"]], kwargs)
            for s in CFG["settings"] for seed in CFG["clustering_seeds"]]
    # Each pair uses its own official joint PCA and K-means fit. Processes share only read-only input files.
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(score_pair, jobs))
    candidate = CFG["settings"][0]["id"]
    l5 = {x["clustering_seed"]: x["mauve"] for x in results if x["setting"] == candidate}
    scores, curves = [], []
    weights = [None, *np.linspace(1e-6, 1 - 1e-6, kwargs["divergence_curve_discretization_size"]), None]
    for (s, seed, *_), r in zip(jobs, results, strict=True):
        name = s["id"]
        header = {"corpus": name, "model": s["model"], "sampler": "SDE", "steps": s["steps"],
                  "sc_cfg": s["sc_cfg"], "clustering_seed": seed}
        row = dict(header, mauve=r["mauve"], l5_minus_base=(l5[seed] - r["mauve"]) if name != candidate else None,
                   reference="owt", n_reference=count, n_generated=count)
        for key in ("requested", "nonempty", "featurized"):
            row[f"reference_{key}"] = summary["owt"][key]
            row[f"generated_{key}"] = summary[name][key]
        scores.append(dict(row, reference_features_sha256=r["p_features_sha256"], generated_features_sha256=r["q_features_sha256"]))
        for i, (w, (x, y)) in enumerate(zip(weights, r["divergence_curve"], strict=True)):
            curves.append(dict(header, point=i, mixture_weight_real=w, exp_minus5_kl_generated_to_mix=x,
                               exp_minus5_kl_real_to_mix=y))
    write_csv(OUT / "divergence_curves.csv", curves)
    write_csv(PROJECT / "mauve_results.csv", scores)


if __name__ == "__main__":
    main()
