# Frozen GenD real-feature preflight

This phase reuses the already reviewed expanded face pilot, rather than starting formal preprocessing or training. The selected GenD weight was located remotely and its actual SHA256 matched the locked value 29104894f4c0b433a34c3bfaf8b1d909eac6f69092f85aa1961f0c8ae6ae5570. The remote selected environment reported torch/timm available and Pyro missing.

## Prepared entry points

- scripts/setup_pilot_env.py installs only missing Pyro support packages, with --no-deps, inside the selected virtual environment. Uses existing pip, uv, or bootstraps pip via ensurepip. Pins a newly installed Pyro to 1.9.1, pyro-api to 0.1.2, opt_einsum to 3.4.0, tqdm to 4.67.1. Existing packages are left in place. A fresh CPU process verifies imports, a finite toy TraceGraph_ELBO update, and unchanged torch/numpy/CUDA build versions. It does not initialize CUDA.
- scripts/build_pilot_bundle.py creates a source-only ZIP containing the local core, configs, required entry points, original GenD PE source and MIT license. It excludes data, images, caches and weights, and records the exact source SHA256 values in payload_manifest.json.
- scripts/real_feature_pilot.py verifies the payload and locks the summary/contract hashes of face_pilot_expanded_20261215_111837. It recomputes the original 48-video selection from the existing metadata and refuses changed role/identity membership, missing/gapped frames, nonincreasing timestamps, path traversal, missing or incorrectly sized crops.

The locally checked pilot metadata produces 47 complete windows / 1,504 frames, with all 48 original videos retained in a ledger. Frame roles are train:real=512, validation:real=256, validation:fake=736. The facefusion failure remains a failed ledger entry and is not replaced. This selected subset is diagnostic-only, not the formal source quota or final evaluation denominator.

## GPU job and outputs

One GPU, 2 CPUs and 16 GB host RAM for a 30-minute preflight budget. GenD uses the locked fine-tuned weight, pretrained=False initialization, frozen parameters, inference transforms and raw float32 output with no L2 cache normalization. Runtime versions and the actual TF32 matmul flag are recorded. Original frame indices and PTS are retained; no new detection, resampling, padding or codec change occurs.

The output directory is new and cannot overwrite a previous run:

- pilot_manifest.csv: 1,504 selected crop records, each with a crop hash and explicit role/frame/time metadata.
- video_ledger.json: all 48 preselected videos including the failure.
- registration.json: source hashes, reviewed input hashes, locked weight, role coverage, GPU/runtime and pilot limits.
- features/: raw features.npy, matching frame manifest, encoder metadata and sequence membership.
- feature_stats.json: raw feature L2 norms, component RMS/mean/max and zero-norm counts by dataset/role/label/engine.
- completion.json: written only after successful extraction/statistics. BNN updates=0, no final-test video/feature content used.

The immediate purpose is to measure real feature scale before configuring the short BNN training pilot. Unit-length synthetic tests do not establish that raw GenD features have unit norm. No AP/mAP, optimal model, convergence or formal tracking result is inferred from this phase.

## Local verification and remaining boundaries

The current local CPU suite has 61 passing tests, including five new checks for pilot membership/roles, retaining failures, original VFR continuity, crop files/hashes, raw norm statistics, and source-only bundle contents. The same builder was checked against the actual downloaded pilot summary/contract without reading missing remote crop files, giving the expected 1,504 rows. The environment CPU probe program also ran successfully locally on the existing local Pyro; this does not verify remote installation or CUDA inference.

The user has now executed the dependency installer and CUDA extraction successfully. The downloaded raw 1504-frame cache passed local hash/geometry checks; see [measured results](REAL_FEATURE_GEOMETRY_2026-12-15.md). These are later results than the preparation-stage 61-test snapshot above. BNN updates remain zero. Full-video/multiface preprocessing, formal balanced training manifests, codec/time controls and the actual BNN training/evaluation remain separate pending work.

Package references: [Pyro 1.9.1](https://pypi.org/project/pyro-ppl/1.9.1/), [pyro-api 0.1.2](https://pypi.org/project/pyro-api/0.1.2/), [opt_einsum 3.4.0](https://pypi.org/project/opt-einsum/3.4.0/), [tqdm 4.67.1](https://pypi.org/project/tqdm/4.67.1/).
