Release Notes
=============

0.5.5 (2026-12-17)
------------------

- ``ScalingInterpolator`` scales the coupler with the resonator frequency as well as kappa. kappa goes as
  L_coup^2 f_r^3, and the interpolator moves f_r to the target by rescaling the resonator line, so the coupler length
  is now also multiplied by ``(f_closest / f_target) ** 1.5`` (``coupling_length`` of a quarter-wave CLT,
  ``finger_length`` of a half-wave NCap). Nothing changes when the closest design already sits at the target f_r.
  On target 4 of the SQuADDS paper, the one far from any stored design, the coupler goes from 345 um to 303 um and
  the simulated kappa from 199.9 kHz to 157.8 kHz against a target of 153.1 kHz (+30.6 % to +3.1 %; HFSS eigenmode,
  same setup for both).

0.5.4 (2026-12-12)
------------------

- QCap's thin-film physics prior is solved faster, by default. On a CPU (macOS, Windows, and Linux without a CUDA GPU),
  dense windows of 2,000 panels or more are checked for indefiniteness before any factorisation, and an indefinite one is
  solved by a float32 Cholesky with a float64 Schur block and refinement. The H-matrix windows are solved by block PCG,
  falling back to the 0.5.3 PCG if it fails, and the work the mesh levels share is done once. On Linux the windows of the
  levels a request solves run in one process pool; ``TLSQ_PRIOR_WORKERS`` sets its size, and 1 means no pool
  (layouts with fewer than 12 conductors, and predictions inside a daemonic process such as a ``multiprocessing.Pool``
  worker, run without one; this holds for the GPU solver's meshing workers too).
  Each pool worker can use up to about 2.9 GB, so a pool takes only as many workers as the free memory allows (the
  smallest free memory of the process's cgroup and its ancestors, e.g. a Slurm job), an explicit ``TLSQ_PRIOR_WORKERS``
  included. A pool worker gets CPUs // workers BLAS threads when the BLAS is fork-safe (OpenBLAS on pthreads, MKL
  sequential or on Intel OpenMP) and one thread otherwise.
  The 100-qubit, 781-conductor chip takes 1.7 min instead of 3.2-3.4 min on an Apple M5 Pro laptop (18 threads: 101 s, median of 3 (95-105 s), against 190-206 s). With the development version of the solver it took 19 min instead of 42 min on
  2 EPYC CPUs and 29 min instead of 62 min on 2 Xeon threads; small components changed little (0.98x to 1.3x), and one
  mid-size layout got slower: the 35-conductor grid, 0.85x with the CPU solver on 32 CPUs of a GH200 node.
  On the nine test layouts and the 100-qubit chip, no entry of the final matrix of 0.1 fF or more moved by more than
  1e-6 relative from 0.5.3. On the laptop chip the largest change is 2.1e-7 (MAE 1.7e-8 fF, RMSE 4.4e-7 fF), so the
  errors against Q3D are unchanged. ``TLSQ_PRIOR_FAST=0`` restores the 0.5.3 solver (``0``, ``false``, ``no`` and
  ``off`` all turn a switch off).
- On Linux with a CUDA GPU, the GPU solver is on by default. The windows are meshed on CPU workers and filled and
  factorised on the GPU: dense up to 60,000 panels or as many as the device memory holds, one window at a time per GPU
  (a process waits at most 5 min for another one's window, then goes ahead without the lock). As in 0.5.3, an indefinite
  window above 12,000 panels is refined, not solved directly.
  A window that runs out of device memory, or hits a CUDA error, is solved again on the CPU; after a CUDA error other
  than out-of-memory, the rest of the process runs on the CPU. On a GH200 node the chip
  takes 35 s instead of 5.2 min with 0.5.3 (72 CPUs and the GPU, through ``CapacitancePredictor``, median of 3: 35.0 s;
  0.5.3: 314 s on 32 CPUs and the GPU), and 41 s on the 72 CPUs alone.
  The mid-size layouts then run their two prior levels in one process instead of two level workers (35 conductors: 8.5 s
  to 5.9 s). Its parity tolerance is 3e-6 relative, not 1e-6. Measured on the GH200 it is bit-identical to 0.5.3's own
  default there (0.5.3's GPU component), and at most 5.9e-7 from 0.5.3 with the GPU hidden (the chip: MAE 4.3e-7 fF,
  RMSE 2.9e-6 fF). The errors against Q3D are unchanged. ``TLSQ_PRIOR_GPU=0`` turns it off (the CPU solver), and so
  does a GPU that fails to start.
- Large layouts spend less time outside the solves, with the same answers bit for bit. The boundary of every conductor
  is sampled in one pass per ring instead of one GEOS call per point (checked against GEOS at first use; GEOS itself if
  they differ), the embedding that runs during the solves returns the array edge table (the networks' inputs no longer
  take 13 s to pack on the chip), the GPU solver keeps its device memory between the windows of a large layout instead
  of freeing it after each one (batch workers and small layouts still free it, so processes sharing a GPU find room), and it meshes on at most 24 workers (``TLSQ_PRIOR_WORKERS`` still sets the count): every fork of the process
  costs time, and 24 keep the GPU busy. On the chip, run back to back in the same job, this took the GH200 from 59-65 s
  to 34 s and the laptop from 95-97 s to 86-89 s.
- With more than 64 threads (a 72-core GH200 node), the prior could segfault in its first seconds (about 1 process in
  20, after the warning "OpenBLAS warning: precompiled NUM_THREADS exceeded"): every numba thread of the H-matrix kernel
  calls scipy's OpenBLAS, which is built for at most 64 callers. That kernel now runs on at most as many threads as the
  loaded OpenBLAS allows; its blocks are unchanged, so the results are bit-identical and the chip time is the same.
- The result's ``prior_stack`` records the solver: ``"solver"`` is ``"eB"`` (CPU), ``"g60LU"`` (GPU), ``"g60LU->cpu"``
  (the GPU until a CUDA error during this request, then the CPU path), ``"certified"`` (the certified mode's Ritz solver)
  or ``"0.5.3"``. Worker processes started after a CUDA error stay on the CPU.

0.5.3 (2026-11-19)
------------------

- ``squadds.ml.inverse``: the TransmonCross Hamiltonian-to-geometry model of Seidel et al.
  (`arXiv:2607.20795 <https://arxiv.org/abs/2607.20795>`__) runs locally, in numpy, with no extra. ``load_model()``,
  ``predict`` (geometry in um) and ``design_options`` (TransmonCross options). Guide: :ref:`transmon-cross-inverse`.
- Tutorial 8 uses it: from a target to a geometry, checked and corrected with QCap.

0.5.2 (2026-11-18)
------------------

- ``load_model`` also fetches the model repository's ``config.json``, so Hugging Face counts each first download of QCap and
  QCap-Fast on the model page. The weights are unchanged; the manifest pins the new revision ``086d76e``.

0.5.1 (2026-11-17)
------------------

- The QCap paper is on arXiv: `arXiv:2611.22057 <https://arxiv.org/abs/2611.22057>`__. The README, the docs, the MCP
  ``squadds://citation`` resource and the permanent paper link now cite it.
- The MCP server reports version 0.2.0 (it was 0.1.0 through SQuADDS 0.5.0, which added the planar capacitance, dataset-source,
  two-transmon and hosted-model tools: 52 tools in all).
- ``TransmonCross(style="SQUID_LOOP_Dolan")`` builds its SQUID loop again (it failed with ``name 'SQUID_LOOP_Dolan' is
  not defined``); the Dolan junction styles survive ``design.rebuild()``, the ``default`` junction follows the qubit's
  orientation, and Tutorial 5 shows the SQUID options (#34).
- Design parameters can be lists: ``squadds.simulations.expand_design_options`` turns list-valued options into one design
  per combination, the sweeps use it, and ``AnsysSimulator.simulate`` returns one result per design (#4).
- Tutorial 16 sizes its worker pool from the CPUs the job may use, not the node's core count, so a 4-CPU Slurm job no
  longer starts 8 processes and runs out of memory.

0.5.0 (2026-11-16)
------------------

**Planar capacitance models** (optional extra ``pip install "squadds[ml]"``). Guide: :doc:`ml_models`.

- New ``squadds.ml.capacitance``: GDS layout -> full N x N Maxwell capacitance matrix (fF, ground first, any N, nets never
  merged). models picked by name: ``load_model("QCap")`` (default), ``load_model("QCap-Fast")``, ``CapacitancePredictor``,
  ``CapacitanceResult`` (checks, timing, ``to_sim_results()``), the physics priors ``physics_prior`` and
  ``optimized_physics_prior``, and the ``squadds-ml predict`` command. Downloads pin a revision and verify sha256.
- The physics prior keeps its memory low at thin substrates (a 10 µm Xmon peaks at about 1.6 GiB) and caches are bounded
  (``SQUADDS_CAPML_CACHE_BYTES``, 1 GiB each by default).
- The capacitance models use all usable cores by default (at most one per 2.5 GB of RAM and 32); ``threads=``,
  ``--threads`` or ``SQUADDS_CAPML_THREADS`` limit it. The 3x3 qubit grid takes 12.5 s on an 18-core Apple M5 Pro
  instead of 24 s at the old 2-thread default, with the same results to rounding.
- ``import squadds`` is lighter: ``Analyzer`` and ``SQuADDS_DB`` load on first use (0.03 s and 32 MiB instead of 1.4 s and
  447 MiB), and importing SQuADDS no longer sets the root logger to INFO.
- Retraining on any compute: ``build_shards``, ``fit``, ``fit_in_family``, ``retrain_collective``, ``squadds-ml train``
  (with a generic SLURM array writer) and validation scoring (``benchmark.score``; test scoring maintainer-only).
- ``PlanarCapacitanceDB`` (``squadds.ml.capacitance.dataset``; no ``[ml]`` extra needed) reads the new
  ``SQuADDS/SQuADDS_PlanarCapacitance`` dataset: raw tables (designs, layouts, simulations, labels, label passes) and
  processed tables (geometric embedding, ``physics_prior``, ``optimized_physics_prior``, model input). Reads are
  pinned to dataset commit ``c7995331`` by default (``DATASET_REVISION``; ``revision="main"`` for the latest), also through
  the ``planar_capacitance`` SQuADDS_DB source. GDS locations come from ``layouts.path``: the exp8 / exp9 GDS sit in
  sub-folders of 5,000 (``gds/exp8/<id // 5000>/``) because Hugging Face caps a folder at 10,000 files.
- ``SQuADDS_DB()`` adds the new families with a Qiskit Metal component as SQuADDS_DB configs (the
  ``planar_capacitance`` source, on by default; ``SQuADDS_DB(sources=("default",))`` gives the previous behaviour, and
  an unreachable dataset falls back to the default rows with one warning); existing rows are unchanged. Existing exp6 / exp7 interdigital rows rebuild with
  ``spine_ledge_rule="tangent"`` automatically.
- ``MLSimulator`` (``squadds.ml.capacitance.bridge``) gives ``AnsysSimulator``-shaped capacitance results from the models;
  ``Analyzer.predict_capacitance`` predicts the closest or interpolated designs.
- The Analyzer supports TransmonPocket and Xmon qubit targets (``squadds.calcs.floating_transmon``):
  ``FloatingTransmonHamiltonian`` (pad-to-pad mode, coupler pads held at ground, C_eff = C12 + C1Σ C2Σ / (C1Σ + C2Σ), g by
  capacitive division) and ``XmonHamiltonian`` (C_Σ = the cross's Maxwell diagonal, so every claw counts; two-claw E_C
  differs from the ``TransmonCross`` convention).
- Data and model contributions: label / layout QC (``squadds.ml.capacitance.qc``), the contribution template
  (``squadds/database/templates/planar_capacitance_contribution``), ``validate_capacitance_contribution``,
  ``contribute_capacitance`` and ``contribute_model`` (Hugging Face pull requests).
- ``squadds.layouts``: versioned layout client, port-complete GDS export, the ``planar-capacitance-graph-v1`` embedding and
  ``export_dataset_gds`` (the dataset's own export: per-family chip margins, layers, port stubs), which ``MLSimulator``
  uses by default so predictions on rebuilt components match predictions on the dataset GDS.
- New components for every dataset family: ``GeneralizedCapConcentric``, ``GeneralizedCapStar`` (with the star export
  styles of ``squadds.components.export_fixups``), ``Xmon``, ``ShieldedCapConcentric``; ``GeneralizedCapNInterdigital``
  gains per-side finger widths (paddles) and an optional tangent spine-ledge rule. Existing geometry is unchanged.
- Tutorials 11–15: predicting capacitance matrices from GDS, the new families in SQuADDS, from layout to Hamiltonian with
  ML, training on your own designs, and contributing capacitance data and models.
- Two coupled transmons with half-wave readout: ``squadds.calcs.coupled_transmons`` (exact transmons and the coupled
  Hamiltonian without the rotating-wave approximation, targets to capacitances and E_J) and ``squadds.layouts.two_transmon``
  (two-Xmon layouts with a gap or interdigital coupler), with MCP tools; a Q3D runner and stored Q3D solves of two final
  layouts in ``scripts/planar_capacitance/two_transmon_q3d/``.
- Known limitation: the scene builder's ``shapely.make_valid`` default (``method="linework"``) drops a ground sliver
  (0.011-0.53 % of the ground area) on 7 of the 60,093 dataset layouts (``largen`` star_multibody test layouts, N 8-12);
  priors, embeddings and the released models use it consistently. ``method="structure"`` would move QCap
  predictions on those 7 by a median of 0.050 % per entry (MAE 0.089 fF, RMSE 0.459 fF; max 14.2 %, 7.61 fF) and is
  planned for a future release.
- The paper's synthetic dataset (surrogate set and generic set, physics-only targets) is a separate download,
  ``SQuADDS/SQuADDS_PlanarCapacitance-Synthetic``; the SQuADDS API does not read it.
- Other substrates: ``predict(..., eps_r=, thickness_um=)``. QCap solves the physics prior at
  the requested stack and correct it with the unchanged networks (calibrated route, recorded in ``result.substrate``); on 15
  held-out designs 0.21-1.02 % (MAE 0.07-0.33 fF, RMSE 0.09-0.45 fF) on every tested stack (Si 10-1000 um, eps_r 3.8-24 at
  350 um), against 0.23 % (0.080 / 0.111 fF) on the training stack: a bounded error, not training-stack accuracy (self
  terms up to 1.22 % (0.79 / 0.86 fF)). Untested combinations warn. QCap-Fast keeps a (1 + eps_r) / (1 + 11.45)
  rescaling of its training-stack prediction and warns on every off-stack call. Training-stack outputs are unchanged
  (bit-identical). There is no ``substrate_rescale`` option.
- Ground and conductors on one GDS layer: the metal is split into numbered pieces and the ground is detected automatically
  (``result.ground_detection``, with a warning and a confidence); ``inspect_layout`` shows the pick on a numbered figure and
  ``ground_pieces=[...]`` (``--ground-pieces``, MCP ``ground_pieces``) overrides it. Two-layer files are unchanged; flattened
  test layouts give bit-identical matrices.
- Every prediction whose physical checks fail (symmetry, signs, closure, positive definiteness) says so in its warnings and
  raises a ``UserWarning``. The model cards and docs quote each model's own in-sample fit and B5 check, and label the
  paper's held-out numbers as the paper's versions; ``QCap-Fast`` is an improved release of the paper's fast model.
- MCP server: ``list_capacitance_models``, ``predict_capacitance_from_gds``, ``query_planar_capacitance``,
  ``get_planar_capacitance_conventions`` and ``validate_capacitance_contribution`` (clear message without ``[ml]``).
- Python 3.11 or newer is required. Python 3.10 reached its end of life in October 2026, and on current macOS its last
  SciPy release (1.15.3) cannot load ``scipy.sparse.linalg``. CI tests Python 3.11, 3.12 and 3.13 on Linux, macOS and
  Windows.

Version 0.4.5
--------------

**Bug Fixes**

- Capped ``pandas`` below 3.0 because ``pyEPR`` still uses the removed
  ``read_csv(delim_whitespace=...)`` argument when parsing Q3D exported
  capacitance matrices. Fresh installs could otherwise solve successfully in
  Ansys, fail while loading the matrix, and surface as a confusing
  ``NoneType`` simulation result.
- ``AnsysSimulator.simulate`` now raises a clear ``RuntimeError`` if a
  low-level simulation path returns no result payload, instead of printing
  ``Simulation Completed Successfully!`` and returning ``None``.

Version 0.4.4 (2026-04-19)
--------------------------

* **Alpha Version 0.4.4**

**Driven-Modal HFSS Simulations**

- Added a new ``squadds.simulations.drivenmodal`` subpackage that provides a stable, production-ready API for HFSS driven-modal workflows on three SQuADDS geometry families: NCap interdigital couplers, qubit-claw structures, and quarter/half-wave qubit-cavity-feedline coupled systems.
- Added typed request/result/spec models (``CapacitanceExtractionRequest``, ``CapacitanceExtractionResult``, ``CoupledSystemDrivenModalRequest``, ``CoupledSystemDrivenModalResult``, ``DrivenModalSetupSpec``, ``DrivenModalSweepSpec``, ``DrivenModalLayerStackSpec``, ``DrivenModalArtifactPolicy``, ``DrivenModalPortSpec``, ``DrivenModalRunManifest``) so driven-modal jobs can be specified, serialized, and resumed without ad-hoc dictionaries.
- Added an explicit, user-visible Qiskit-Metal layer-stack profile (``squadds_hfss_v1``) with thickness-only overrides; substrate/metal materials remain fixed by preset. Layer stacks are emitted as CSV alongside every run and re-attached on restart.
- Added an ``AnsysSimulator.run_drivenmodal(request, *, checkpoint_dir=None, export_artifacts=True)`` entrypoint that initializes a checkpointed driven-modal run from a typed request without bypassing the existing ``AnsysSimulator`` lifecycle.
- Added resumable artifact/checkpoint manifests (``squadds.simulations.drivenmodal.artifacts``) so a crash or restart does not require re-solving sweep points whose Touchstone/parquet artifacts are already on disk.
- Added port-spec builders (``build_capacitance_port_specs``, ``build_coupled_system_port_specs``, ``split_rendered_ports``) that produce Qiskit-Metal-compatible ``port_list`` / ``jj_to_port`` payloads from declarative port mappings, with strict validation of ``component`` / ``pin`` / ``metadata`` inputs.
- Added pure post-processing helpers for coupled systems (``calculate_chi_hz``, ``calculate_g_from_chi``, ``calculate_kappa_hz``, ``calculate_loaded_q``, ``y_to_s``, ``terminate_port_y``) that operate on raw Y-parameter tensors and return SQuADDS-native Hamiltonian quantities.
- Added admittance-to-capacitance helpers (``capacitance_matrix_from_y``, ``capacitance_dataframe_from_y_sweep``, ``maxwell_capacitance_dataframe``) for NCap and qubit-claw extraction.
- Added a JJ-port admittance toolkit (``squadds.simulations.drivenmodal.qubit_admittance``) with parallel ``R || L || C`` JJ models, terminated-port admittance reduction (Schur-complement based, with explicit short-circuit handling), zero-crossing extraction of the linear qubit pole, and ``scqubits``-backed transmon ``f_q`` / ``alpha`` extraction from saved ``Y33`` data.
- Added HFSS-data plumbing (``parameter_dataframe_to_tensor``, ``network_from_parameter_dataframe``, ``write_touchstone_from_dataframe``) that converts pyEPR parameter tables into dense complex tensors and exports first-class Touchstone artifacts via ``scikit-rf``.
- Added live-design helpers (``create_multiplanar_design``, ``write_qiskit_layer_stack_csv``, ``apply_cryo_silicon_material_properties``) that align driven-modal HFSS with the existing eigenmode/Q3D convention of cryogenic silicon (``epsilon_r = 11.45``, ``loss_tangent = 1e-7``) instead of the AEDT room-temperature default.
- Exposed the new request/result/spec models as top-level ``squadds.simulations`` exports so users can compose driven-modal runs without importing private modules.

**AnsysSimulator Improvements**

- Hardened ``AnsysSimulator.update_simulation_setup`` against ``None``, empty, and non-``dict`` setup payloads in both the unknown-parameter discovery loop and the final update loop, so malformed entries are skipped with a warning instead of raising.
- Made ``update_simulation_setup`` non-interactive friendly: when ``input()`` raises ``EOFError`` (e.g. CI, scripts, MCP), unknown parameters are auto-accepted with a clear console message instead of crashing.
- Replaced non-ASCII glyphs in the ``AnsysSimulator`` console output (simulation plan banners, status checks, parameter prompts) with ASCII so Windows ``cp1252`` consoles no longer mangle the logs.
- Refactored ``setMaterialProperties`` to prefer the live HFSS renderer's already-open project/design when patching cryogenic silicon, with safe ``ansys.aedt.core`` fallbacks; added DI-friendly ``materials_factory`` / ``hfss_factory`` hooks for testability.
- Hardened material lookups against PyAEDT versions where ``Materials.exists_material(...)`` returns a boolean rather than the material object: helpers now try ``checkifmaterialexists`` first and only mutate values that actually expose ``permittivity`` / ``dielectric_loss_tangent``.

**MCP Server**

- Added a built-in `Model Context Protocol (MCP) <https://modelcontextprotocol.io>`_ server that lets AI coding assistants (Claude, Cursor, VS Code Copilot, Gemini, Codex) interact with the SQuADDS database through the standardized MCP protocol.
- **16 MCP Tools**: Database browsing, design search (``find_closest_designs``), physics-based interpolation (``interpolate_design``), Qiskit-Metal code snippet generation (``get_qiskit_metal_snippet``), contributor info, and more.
- **6 MCP Resources**: Version info, citation, component lists, dataset summaries, and a comprehensive CPW layout guide (``squadds://layout-guide``) specifying impedance matching, feedline topology, and airbridge generation.
- **3 MCP Prompts**: Guided workflow templates for designing fab-ready qubit-cavity chips (``design_fab_ready_chip``), exploring the database, and finding optimal designs.
- Run with ``uv run squadds-mcp`` (stdio) or ``SQUADDS_MCP_TRANSPORT=streamable-http uv run squadds-mcp`` (HTTP).
- Works with Claude Desktop, Claude Code, Cursor, VS Code, Antigravity, Gemini CLI, and OpenAI Codex.
- Full documentation: `MCP_README.md <https://github.com/LFL-Lab/SQuADDS/blob/master/MCP_README.md>`_ and `MCP_DEVELOPER_GUIDE.md <https://github.com/LFL-Lab/SQuADDS/blob/master/MCP_DEVELOPER_GUIDE.md>`_.
- Added CI workflows for MCP testing (nightly compatibility checks against latest PyPI SQuADDS) and automated sync notifications on new releases.

**Refactor and Maintainability**

- Refactored large internal modules into smaller helper modules while preserving the public SQuADDS APIs.
- Kept `squadds.core.*`, `squadds.simulations.*`, and contributor/database entrypoints as compatibility facades over the refactored internals.
- Added characterization tests around the extracted helper modules to make future cleanup safer.

**Testing and CI**

- Added a dedicated `integration-smoke` workflow job that runs `tests/mvp_test.py` on GitHub Actions with live Hugging Face access enabled.
- Restored visible MVP smoke-test output in CI logs so collaborators can inspect the merged dataframe, closest-match result, interpolated design, and setup payloads directly.
- Improved test logging for integration debugging by using explicit pytest tracebacks/output settings in CI.

**Documentation**

- Added runnable driven-modal tutorial scripts to ``tutorials/``:
   - ``Tutorial-9_DrivenModal_Capacitance_Extraction.py`` (NCap and qubit-claw capacitance extraction from driven-modal Y-parameters).
   - ``Tutorial-10b_DrivenModal_Qubit_Port_Admittance.py`` (qubit ``Y33`` extraction with model-sweep / feedline-termination sensitivity analysis).
   - ``Tutorial-10_DrivenModal_Combined_Hamiltonian_Extraction.py`` (single render, segmented qubit/bridge/resonator sweeps, end-to-end Hamiltonian comparison table).
- Added a ``tutorials/export_docsite_notebooks.py`` utility that converts the ``# %%`` script tutorials into ``.ipynb`` notebooks for both the ``tutorials/`` directory and the public docsite.
- Published the two production-ready notebooks to the docsite tutorial index:
   - ``Tutorial-9_DrivenModal_Capacitance_Extraction.ipynb``.
   - ``Tutorial-10_DrivenModal_Combined_Hamiltonian_Extraction.ipynb`` (docsite-facing renumbering of Tutorial 12).
- Added a regression test (``tests/test_drivenmodal_tutorial_docs.py``) that fails if the shipped notebook artifacts disappear or lose the Tutorial 5-style title/license/footer cell structure.
- Added MCP server unit tests (43 tests covering schemas, utilities, and server creation).

**Dependencies**

- Added ``scikit-rf>=1.2`` as a runtime dependency to support Touchstone export and ``Network``-based post-processing for driven-modal coupled systems.
- Updated the `datasets` floor and lockfile so live Hugging Face metadata with `Json` feature types remains compatible during MVP smoke tests.
- Added optional ``mcp`` dependency group: ``mcp[cli]>=1.9``, ``pydantic>=2.0``.

**Bug Fixes**

- ``SQuADDS_DB.create_system_df`` (and therefore any ``Analyzer``-derived dataframe for the qubit+cavity coupled system) now inflates JSON-string sub-payloads in ``design_options_qubit`` / ``design_options_cavity_claw`` / ``design_options`` into real dicts. Previously, datasets that stored ``cplr_opts`` / ``lead`` / ``meander`` as JSON strings (current HuggingFace dataset schema) broke downstream workflows that mutate those fields via nested dict access (e.g. ``pred_df.design_options_cavity_claw.iloc[0]["cplr_opts"][key] = value``).
- ``Analyzer.find_closest`` now recomputes when any of the requested ``target_params`` columns are absent from the cached dataframe instead of raising ``KeyError`` mid-search.
- ``QubitCavity.make_cpws`` now preserves caller-provided ``lead`` and ``meander`` overrides (using ``setdefault`` instead of unconditional assignment), and actually applies the previously-discarded ``min(fillet, spacing/2.1)`` clamp so meander geometries stop self-intersecting on the Windows/Ansys validation machine.
- ``QubitCavity.make_qubit`` / ``make_cavity`` / ``make_cpws`` now use explicit key checks for ``cpw_opts`` / ``cpw_options`` and ``coupler_options`` / ``cplr_opts`` instead of bare ``except`` blocks, so the underlying ``KeyError`` is raised cleanly when neither alias is present.
- Tutorial driven-modal flows now work around a ``pyEPR.load_ansys_project(...)`` path-duplication bug when ``QHFSSRenderer`` is initialized with both ``project_path`` and ``project_name``.
- Fixed a `ScalingInterpolator` regression where NumPy was not imported during interpolation scaling.
- Fixed half-wave parquet output writing so reruns overwrite expected artifacts even when the destination directory already exists.
- Fixed helper edge cases found during refactor review, including option-key detection, sweep chunk key preservation, optional merger-term handling, contributor token fallback behavior, and live dataset setup/design payload normalization.

**Backwards-Compatibility Notes**

- ``QubitCavity.make_cpws`` default ``lead.start_straight`` changed from ``"75um"`` to ``"150um"`` (carried over from the QubitCavity geometry fix). Users who previously did not specify ``lead.start_straight`` in ``cavity_claw_options.cpw_opts.left_options`` will see a longer initial straight section in the meandered CPW. Pass an explicit ``lead.start_straight`` override to restore the prior geometry.
- The fillet on the meandered CPW is now actually clamped to ``min(provided_fillet, spacing/2.1)``; previously this calculation was performed but its result was discarded. Geometries that relied on the unclamped fillet may render slightly differently.

---

Version 0.4.3 (2026-01-28)
--------------------------

* **Alpha Version 0.4.3**

**Performance Improvements**

- Great speedup of halfwave cavity workflows (**seconds now instead of minutes*!**)
- Replaced `joblib` with NumPy vectorization in `Analyzer.find_closest`, making database queries instant and eliminating overhead.
- Added `numba.prange` support for true multi-core CPU utilization during parameter extraction.

**New Features**

- `AnsysSimulator` is now stateful (stores `device_dict`).
- Added `update_simulation_setup(target, **kwargs)` for granular hyperparameter updates:
    - Supports `target="qubit"`, `"cavity_claw"`, `"coupler"`, `"generic"`, or `"all"`.
    - Intelligently maps targets to correct setup dictionaries based on system type.
    - Interactive confirmation for unknown parameters to prevent typos and for specifying more hyperparameters.
- Added `get_simulation_setup(target)` to view current setup parameters in formatted tables.
- `simulate()` now uses valid internal state if no argument is provided.
- **Transparency:** Prints simulation hyperparameters securely before execution.
- All three setups (`setup_qubit`, `setup_cavity_claw`, `setup_coupler`) now properly included in half-wave cavity dataframes.
- Added `update_design_parameters(**kwargs)` for direct geometry modification.

**Bug Fixes**

- Corrected `N=4` (Quarter-Wave) hardcoding to `N=2` (Half-Wave) in `objects.py`.
- Resolved `TerminatedWorkerError` by removing process-based parallelism in favor of vectorization.
- Fixed `KeyError` in `run_eigenmode` for NCap simulations.
- Fixed `SettingWithCopyWarning` and linting errors in `analysis.py`.

**Improvements**

- Cleaned up unused parallel processing methods and dependencies.
- Improved code stability across operating systems (macOS, Windows, Linux).
- Added `rich` for beautiful, colored terminal status outputs during simulations.

---

Version 0.4.2 (2026-01-27)
--------------------------

* **Alpha Version 0.4.2**

**Bug Fixes**

- Fixed a critical `Numba` compilation error in half-wave cavity calculations by replacing incompatible `Convert` utility calls with JIT-compatible implementations.

---

Version 0.4.1 (2026-01-23)
--------------------------

* **Alpha Version 0.4.1**

**Improvements**

- A more accurate coupling strength calculation, see :download:`g_derivation.pdf <resources/g_derivation.pdf>`

**Bug Fixes**

- Fixed a critical issue in Ansys simulations by pinning the ``pyaedt`` dependency to a compatible version (0.23).

---

Version 0.4.0 (2025-01-09)
--------------------------

* **Alpha Version 0.4.0 [MAJOR INFRASTRUCTURE RELEASE]**

**Breaking Changes**

- Migrated from ``setup.py`` to modern ``pyproject.toml`` (PEP 621)
- Switched from ``qiskit-metal`` to ``quantum-metal>=0.5.0`` (ARM64 compatible)
- Removed Conda-based installation; now uses ``uv`` for package management
- Python 3.10+ required (dropped 3.9 support)
- NumPy pinned to ``<2.0`` for quantum-metal compatibility

**New Features**

- Full native Apple Silicon (ARM64) support via quantum-metal
- Modern ``uv`` package management for faster, more reliable installs
- Added ``ruff`` linting to development dependencies
- Added PySide6 for modern Qt GUI support
- Cross-platform CI/CD testing on Python 3.10, 3.11, 3.12

**Performance Improvements**

- **~7x speedup** for half-wave cavity Hamiltonian parameter calculations
- Added LRU caching for transmon E01/anharmonicity calculations
- Pre-compute unique EC values before parallel processing to avoid redundant matrix diagonalizations
- Vectorized EC calculation using numba for array processing
- Optimized value mapping using numpy ``searchsorted`` (O(log n) instead of O(n))
- Reduced transmon calculations from ~16.5M to ~1934 unique values for typical datasets

**Infrastructure**

- Replaced all CI/CD workflows with ``astral-sh/setup-uv`` action
- Added ``uv.lock`` for reproducible builds
- Updated Docker image to use uv instead of Conda
- Modernized PyPI publishing with trusted publishing (OIDC)
- Added ruff configuration in pyproject.toml

**Dependencies Removed (Bloatware)**

- ``memory_profiler`` (unused)
- ``addict`` (unused)
- ``dask`` (transitive)
- ``pyarrow`` (transitive)
- ``cython`` (build-time only)
- ``qutip`` (transitive via scqubits)

**Dependencies Added**

- ``matplotlib`` (was missing)
- ``shapely`` (was missing)
- ``pyside6`` (for quantum-metal)
- ``ruff`` (dev dependency)

**Documentation**

- Completely rewrote installation instructions for uv workflow
- Updated developer notes with new development setup
- Simplified getting started guide
- Removed all Conda/environment.yml references

**Bug Fixes**

- Fixed deprecated ``HfFolder`` import (replaced with ``get_token()``)
- Fixed version consistency checks in prepare-release workflow

---

Version 0.3.7 (2024-03-19)
--------------------------

* **Alpha Version 0.3.7**

**New Features**

- Added automated version bumping workflow
- Added Palace tutorial with EPR calculations
- Added ML interpolation notebook
- Added SQuADDS WebUI tutorial
- Added GDS post-processing files for DVK foundry
- Added support for airbridges
- Added DeepWiki integration for codebase chat
- Added contribution portal integration

**Documentation**

- Updated Tutorial 7 with EPR calculations and improved formatting
- Updated Tutorial 8 with ML interpolation examples
- Added Apple Silicon installation instructions
- Fixed broken links in tutorials
- Added Qiskit Metal Fall Fest ML interpolation tutorial link
- Updated contribution guidelines and documentation
- Added issue templates and improved issue management

**Bug Fixes**

- Fixed branch name inconsistency in Docker workflow
- Updated outdated GitHub Actions versions
- Fixed GUI/design bug in Tutorial 7 leading to 4 ports on TL
- Fixed KLayout version compatibility issues
- Fixed broken links in documentation

**Infrastructure**

- Added automated contributor list updates
- Improved CI/CD pipeline with version bumping
- Added automated release notes generation

---

Version 0.3.6 (2024-10-13)
--------------------------

* **Alpha Version 0.3.6**

**Bug Fixes**

- Fixed bugs in the `AnsysSimulator` code
- Added non local rst dependencies for contributor list
- Added some more db access methods

---

Version 0.3.5 (2024-10-11)
--------------------------

* **Alpha Version 0.3.5 [MAJOR RELEASE]**

**New Features**

- Added methods to `Analysis` to retrieve design parameters easily from any dataframe with `design_options` column
- Added custom TransmonCross and JJ elements
- Added methods for getting `design_df` from ML interpolations
- Added some gds post-processing methods for gds files

**Bug Fixes**

- Fixed bugs in the `AnsysSimulator` code
- Minor bug fixes in string inconsistencies and better error messaging

**Change Log**

https://github.com/LFL-Lab/SQuADDS/compare/v0.3.4...v0.3.5

---

Version 0.3.4 (2024-09-27)
--------------------------

* **Alpha Version 0.3.4**

**New Features**

- Fixed unicode error in local builds on Windows
- Added measured device data API
- Added more data columns to experimental device


---

Version 0.3.3 (2024-09-20)
--------------------------

* **Alpha Version 0.3.3**

**New Features**

- Patched some bugs in simulation and contribution info query

---

Version 0.3.2 (2024-08-30)
--------------------------

* **Alpha Version 0.3.2**

**New Features**

- Patched a bug in simulation of some half-wave cavity resonator systems

---

Version 0.3.1 (2024-08-16)
--------------------------

* **Alpha Version 0.3.1**

**New Features**

- Added added methods for showing better contributions and measured device information (includes fabublox recipes)
- Updated tutorials (1,3 and 3p5)

---

Version 0.3.0 (2024-08-12)
--------------------------

* **Alpha Version 0.3.0**

**New Features**

- Added support for half-wave cavity resonators

---

Version 0.2.36 (2024-07-06)
--------------------------

* **Alpha Version 0.2.36**

**Breaking Changes**

- support for `NCap` and `CapNInterdigitalTee` strings everywhere in HuggingFace and the codebase (**`Ncap` will be dropped in the future**)
- `select_coupler` would no longer be supported. Use `select_resonator_type` instead
-  `Analyzer` object no longer requires `SQuADDS_DB()` in its constructor

**New Features**

- Added the option to create lambda/2 resonators
- Interpolation support for lambda/2 resonators

**Improvements**

- Added `chi` as a query parameter
- Better and more intuitive API
- "hot reload" of `Analyzer` object
- Updated documentation and tutorials
- Added `release-drafter` for automated release notes

**Bug Fixes**

- Fixed bugs in Simulation Code (simulation of CapNInterdigitalTee and half feature-half_wave_cavity)

---

Version 0.2.35 (2024-07-04)
--------------------------

* **Alpha Version 0.2.35**

**Bug Fixes**

- Bug in accessing simulation data from HuggingFace has been patched

**Documentation**

- Added `FAQ <https://lfl-lab.github.io/SQuADDS/source/getting_started.html#accessing-the-database>`_ for issue with accessing HF data on SQuADDS releases < 0.2.35

Version 0.2.34 (2024-07-04)
--------------------------

* **Alpha Version 0.2.34**

**Bug Fixes**

- Addressed API to only show sim data configs
- Fixed a bug in AnsysSimulator for setup_dict for qubit-cavity systems
- Fixed bugs for geometries extracted from interpolator (and utils.py)

**Documentation**

- Added tutorial3p5 files
- Added README.md, wish_list.md, and docs/source/developer/index.rst from feature-half_wave_cavity (latest)

---

Version 0.2.33 (2024-03-14)
--------------------------

* **Alpha Version 0.2.33**

- Bug fixes in ansys_simulator code for whole device `sweep` functionality
- Added multiple helper/utility methods for ansys simulations
- Methods added to clulate chi, full dispersive shift of the cavity
- Updated `requirements.txt` and documentation
- Added method to set `GITHUB_TOKEN`

Version 0.2.32 (2024-02-02)
--------------------------

* **Alpha Version 0.2.32**

- Bug fix in ansys_simulator code
- Fixed hyperlinks

Version 0.2.31 (2024-01-17)
--------------------------

* **Alpha Version 0.2.31**

- Bug fix in contributor validation function


Version 0.2.3 (2024-01-17)
--------------------------

* **Alpha Version 0.2.3**

- Bug fixes in simulator engine

- Added sweep functionality to simulator

- Updated Tutorial 2 to reflect changes in simulator code

- Added functionality for adding to existing configurations

- Completed Tutorial 3


Version 0.2.2 (2024-01-10)
--------------------------

* **Alpha Version 0.2.2**

- Documentation added to the entire codebase


Version 0.2.1 (2024-01-10)
--------------------------

* **Alpha Version 0.2.1**

- Bug fixes:

  - change `"c"` to `"readout"` in both code and database entries

- Handled Warnings from pyaedt

Version 0.2 (2023-12-24)
--------------------------

* **Alpha Version 0.2**

- Simulator functionalities added

- Tutorial-2_Simulate_interpolated_designs added

- Issues with automated docsite generator persist


Version 0.1.7 (2023-12-23)
--------------------------

* **Alpha Version 0.1.7**

- Fixed issues with automated docsite generator

- Standardized path imports in all files

- Version to merge with simulator functionalities

Version 0.1.6 (2023-12-20)
--------------------------

* **Alpha Version**

  - Database hosted on `HuggingFace <https://huggingface.co/datasets/SQuADDS/SQuADDS_DB>`_

  - Pre-simulated data on TransmonCross, Cavity with Claw and Couplers only.

  - Closest pre-simulated design and interpolated design retrieval implemented

  - Interpolation logic based on our `paper <https://arxiv.org/>`_

  - Tutorials on basic usage, contribution, and simulation added

  - pypi package created
