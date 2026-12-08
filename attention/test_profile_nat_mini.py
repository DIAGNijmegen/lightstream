"""CPU-only checks for profile accounting and measurement boundaries."""
import ast
import csv
import copy
import json
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock
import unittest


SOURCE = Path(__file__).with_name("profile_nat_mini.py")
sys.path.insert(0, str(SOURCE.parent))
SPEC = importlib.util.spec_from_file_location("profile_nat_mini_under_test", SOURCE)
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


class ProfileAccountingTests(unittest.TestCase):
    def test_module_compile_source_boundary_and_checkpoint_names(self):
        tree = ast.parse(SOURCE.with_name("full_nat_mini_flex.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FlexNeighborhoodAttention2D")
        methods = {node.name: node for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        init_src = ast.unparse(methods["__init__"])
        forward_src = ast.unparse(methods["forward"])
        impl_src = ast.unparse(methods["_module_forward"])
        self.assertIn("compile_scope: str='kernel'", init_src)
        self.assertIn("torch.compile(self._module_forward, mode=compile_mode, fullgraph=True)", init_src)
        self.assertIn("neighborhood_block_mask", forward_src)
        self.assertNotIn("neighborhood_block_mask", impl_src)
        self.assertIn("self.kernel(q, k, v", impl_src)
        self.assertIn("self.qkv(x)", impl_src)
        self.assertIn("self.proj(out)", impl_src)
        self.assertNotIn("torch.compile", impl_src)
        registered = {node.targets[0].attr for node in ast.walk(methods["__init__"])
                      if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
                      and isinstance(node.targets[0].value, ast.Name) and node.targets[0].value.id == "self"}
        self.assertTrue({"qkv", "proj", "rpb"}.issubset(registered))

    def test_constructor_compile_scope_selection_with_mocks(self):
        tree = ast.parse(SOURCE.with_name("full_nat_mini_flex.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FlexNeighborhoodAttention2D")
        init_node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        impl_node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_module_forward")
        init_node = ast.fix_missing_locations(copy.deepcopy(init_node))
        init_node.body[0] = ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="FakeModule", ctx=ast.Load()), attr="__init__", ctx=ast.Load()), args=[ast.Name(id="self", ctx=ast.Load())], keywords=[]))
        init_node = ast.fix_missing_locations(init_node)

        class FakeModule:
            def __init__(self): pass

        class Dropout:
            def __init__(self, p): self.p = p

        class Source:
            qkv = types.SimpleNamespace(in_features=8)
            proj = object()
            rpb = None
            num_heads, head_dim, kernel_size, dilation, scale = 2, 4, (3, 3), (1, 1), 0.5
            attn_drop_rate = 0.0
            attn_drop = types.SimpleNamespace(p=0.0)
            proj_drop = types.SimpleNamespace(p=0.0)

        for scope, mode, expected_count, fullgraph in (("module", "default", 1, True), ("kernel", "default", 1, False), ("module", "eager", 0, None)):
            calls = []
            fake_torch = types.SimpleNamespace(Tensor=object, compile=lambda fn, **kw: (calls.append((fn, kw)) or fn))
            fake_nn = types.SimpleNamespace(Module=FakeModule, Parameter=lambda value: value, Dropout=Dropout)
            namespace = {"nn": fake_nn, "Any": object, "torch": fake_torch, "copy": copy, "flex_attention": object(), "FakeModule": FakeModule}
            exec(compile(ast.Module(body=[init_node, impl_node], type_ignores=[]), str(SOURCE), "exec"), namespace)
            target = type("Target", (FakeModule,), {"__init__": namespace["__init__"], "_module_forward": namespace["_module_forward"]})(Source(), {}, mode, 64, "pre", scope)
            self.assertEqual(len(calls), expected_count)
            if fullgraph:
                self.assertIs(calls[0][0].__self__, target)
                self.assertIs(calls[0][0].__func__, target._module_forward.__func__)
                self.assertIs(calls[0][1].get("fullgraph"), True)
                self.assertIs(target.kernel, namespace["flex_attention"])
            elif calls:
                self.assertIs(calls[0][0], namespace["flex_attention"])
                self.assertNotIn("fullgraph", calls[0][1])

    def test_whole_peak_is_max_of_forward_and_backward(self):
        runs = [
            {"baseline_allocated_bytes": 100, "forward_peak_allocated_bytes": 180,
             "backward_peak_allocated_bytes": 250, "whole_peak_allocated_bytes": 250,
             "baseline_reserved_bytes": 512, "forward_peak_reserved_bytes": 768,
             "backward_peak_reserved_bytes": 1024, "whole_peak_reserved_bytes": 1024},
            {"baseline_allocated_bytes": 110, "forward_peak_allocated_bytes": 210,
             "backward_peak_allocated_bytes": 200, "whole_peak_allocated_bytes": 210,
             "baseline_reserved_bytes": 512, "forward_peak_reserved_bytes": 900,
             "backward_peak_reserved_bytes": 800, "whole_peak_reserved_bytes": 900},
        ]
        result = PROFILE.summarize_memory(runs)
        self.assertEqual(result["whole_peak_allocated_bytes"], 250)
        self.assertEqual(result["whole_peak_reserved_bytes"], 1024)
        self.assertEqual(result["whole_peak_allocated_mib"], 250 / (1024**2))

    def test_small_accuracy_deltas_keep_visible_precision(self):
        self.assertEqual(PROFILE.fmt(2.5e-6), "2.500e-06")

    def test_invalid_peak_accounting_is_rejected(self):
        record = {"baseline_allocated_bytes": 200, "forward_peak_allocated_bytes": 190,
                  "backward_peak_allocated_bytes": 250, "whole_peak_allocated_bytes": 250,
                  "baseline_reserved_bytes": 500, "forward_peak_reserved_bytes": 500,
                  "backward_peak_reserved_bytes": 500, "whole_peak_reserved_bytes": 500}
        with self.assertRaises(ValueError):
            PROFILE.summarize_memory([record])

    def test_supervisor_source_imports_no_torch_at_module_load(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        imported = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module for node in tree.body if isinstance(node, ast.ImportFrom)}
        self.assertNotIn("torch", imported)

    def test_timed_measurement_region_has_no_cpu_tensor_copies(self):
        source = SOURCE.read_text(encoding="utf-8")
        fn = source[source.index("def measure_once("):source.index("def memory_pass(")]
        timed = fn[fn.index("w0 = time.perf_counter()"):fn.index("w1 = time.perf_counter()")]
        self.assertNotIn(".cpu(", timed)
        self.assertNotIn("register_forward_hook", fn)
        self.assertNotIn("clone(", timed)

    def test_speedups_use_only_valid_same_precision_baselines(self):
        rows = [
            {"case": "f32_nat", "precision": "float32", "implementation": "natten_gemm", "status": "pass", "warm_total_wall_ms": 20.0, "peak_allocated_mib": 100.0},
            {"case": "f32_flex", "precision": "float32", "implementation": "flex_triton", "status": "pass", "warm_total_wall_ms": 10.0, "peak_allocated_mib": 50.0},
            {"precision": "float16_amp", "implementation": "flex_triton", "status": "pass", "warm_total_wall_ms": 1.0, "peak_allocated_mib": 1.0},
            {"precision": "float32", "implementation": "flex_eager", "status": "invalid", "warm_total_wall_ms": 1.0, "peak_allocated_mib": 1.0},
        ]
        PROFILE.attach_comparisons(rows)
        self.assertEqual(rows[1]["speedup_vs_natten"], 2.0)
        self.assertEqual(rows[1]["memory_ratio_vs_natten"], 2.0)
        self.assertNotIn("speedup_vs_natten", rows[2])
        self.assertNotIn("speedup_vs_natten", rows[3])

    def test_summary_exports_backward_device_column(self):
        row = {"case": "float32_flex_eager", "status": "pass", "warm_backward_including_loss_device_ms": 4.25,
               "correctness_summary": {"classification": "valid; diagnostic drift", "input_gradient_max_abs": 0.1}}
        with tempfile.TemporaryDirectory() as temporary:
            PROFILE.write_summary(Path(temporary), [row])
            with (Path(temporary) / "profile.csv").open(encoding="utf-8", newline="") as stream:
                exported = next(csv.DictReader(stream))
            self.assertEqual(exported["warm_backward_including_loss_device_ms"], "4.25")

    def test_worker_cli_accepts_case_configuration(self):
        for enabled in (False, True):
            argv = [str(SOURCE), "--worker", "profile", "--precision", "float64", "--implementation", "natten_gemm", "--fixture", "fixture.pt", "--oracle", "oracle.pt", "--result", "result.json"]
            if enabled:
                argv.append("--trace-enabled")
            with self.subTest(trace_enabled=enabled), mock.patch.object(sys, "argv", argv), mock.patch.object(PROFILE, "worker", return_value=0) as worker:
                self.assertEqual(PROFILE.main(), 0)
                namespace = worker.call_args.args[0]
                self.assertEqual(namespace.precision, "float64")
                self.assertEqual(namespace.implementation, "natten_gemm")
                self.assertEqual(namespace.trace_enabled, enabled)

    def test_worker_cli_forwards_compiler_configuration(self):
        argv = [str(SOURCE), "--worker", "profile", "--precision", "float32", "--implementation", "flex_triton", "--fixture", "fixture.pt", "--oracle", "oracle.pt", "--result", "result.json", "--compile-mode", "max-autotune-no-cudagraphs", "--mask-block-size", "64", "--kernel-options", '{"BLOCK_M":64}']
        with mock.patch.object(sys, "argv", argv), mock.patch.object(PROFILE, "worker", return_value=0) as worker:
            self.assertEqual(PROFILE.main(), 0)
            ns = worker.call_args.args[0]
            self.assertEqual((ns.compile_mode, ns.mask_block_size, ns.kernel_options), ("max-autotune-no-cudagraphs", 64, '{"BLOCK_M":64}'))

    def test_worker_cli_compile_scope_defaults_and_module_option(self):
        base = [str(SOURCE), "--worker", "profile", "--precision", "float32", "--implementation", "flex_triton", "--fixture", "f", "--oracle", "o", "--result", "r"]
        for extra, expected in (([], "kernel"), (["--compile-scope", "module"], "module")):
            with mock.patch.object(sys, "argv", base + extra), mock.patch.object(PROFILE, "worker", return_value=0) as worker:
                self.assertEqual(PROFILE.main(), 0)
                self.assertEqual(worker.call_args.args[0].compile_scope, expected)

    def test_worker_cli_accepts_internal_eager_case_mode(self):
        argv = [str(SOURCE), "--worker", "profile", "--precision", "float32", "--implementation", "natten_gemm", "--fixture", "fixture.pt", "--oracle", "oracle.pt", "--result", "result.json", "--compile-mode", "eager"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(PROFILE, "worker", return_value=0) as worker:
            self.assertEqual(PROFILE.main(), 0)
            self.assertEqual(worker.call_args.args[0].compile_mode, "eager")

    def test_default_ids_are_stable_and_tuned_ids_are_unique(self):
        case = ("float32", "flex_triton", "gemm", "default")
        self.assertEqual(PROFILE.case_id(case), "float32_flex_triton")
        self.assertNotEqual(PROFILE.case_id(case, 128, {}, "default"), PROFILE.case_id(case, 128, {"BLOCK_M": 64}, "default"))
        self.assertNotEqual(PROFILE.case_id(case, 64, {}, "default"), PROFILE.case_id(case, 128, {}, "default"))
        self.assertEqual(PROFILE.case_id(case), "float32_flex_triton")
        self.assertEqual(PROFILE.case_id(case, scope="module"), "float32_flex_triton_default_b128_module")

    def test_supervisor_forwards_config_and_reports_unique_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            assets = base / "assets"
            assets.mkdir()
            (assets / "fixture.pt").write_bytes(b"fixture")
            (assets / "oracle_fp64.pt").write_bytes(b"oracle")
            output = base / "fresh"
            tuned_case = "float32_flex_triton_max-autotune-no-cudagraphs_b128_o" + __import__("hashlib").sha256(b'{"BLOCK_M": 64}').hexdigest()[:8] + "_module"
            ns = types.SimpleNamespace(output_dir=str(output), reuse_assets=str(assets), seed=1,
                precisions="float32", implementations="flex_triton", case=[tuned_case], natten_reference="gemm",
                warmups=5, iterations=30, memory_iterations=3, trace=[tuned_case], verbose=False,
                compile_mode="max-autotune-no-cudagraphs", compile_scope="module", mask_block_size=128, kernel_options='{"BLOCK_M":64}')
            seen = []
            def child(args, log, env):
                seen.append(args)
                result_path = Path(args[args.index("--result") + 1])
                result_path.write_text(json.dumps({"status":"pass","case":result_path.stem,"precision":"float32","implementation":"flex_triton","warm_total_wall_ms":1,"peak_allocated_mib":1}), encoding="utf-8")
                return 0, ""
            with mock.patch.object(PROFILE, "run_child", side_effect=child):
                self.assertEqual(PROFILE.supervisor(ns), 0)
            command = seen[0]
            self.assertIn("--compile-mode", command)
            self.assertEqual(command[command.index("--compile-mode") + 1], "max-autotune-no-cudagraphs")
            self.assertEqual(command[command.index("--compile-scope") + 1], "module")
            self.assertEqual(command[command.index("--mask-block-size") + 1], "128")
            self.assertEqual(json.loads(command[command.index("--kernel-options") + 1]), {"BLOCK_M": 64})
            self.assertIn("--trace-enabled", command)
            report = json.loads((output / "profile.json").read_text(encoding="utf-8"))
            self.assertIn("max-autotune-no-cudagraphs_b128_o", report["cases"][0]["case"])

    def test_non_triton_kernel_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires kernel-options BACKEND=TRITON"):
            PROFILE.validate_kernel_options('{"BACKEND":"FLASH"}')
            # Validation of backend compatibility is performed by CLI/supervisor.
            PROFILE.supervisor(types.SimpleNamespace(kernel_options='{"BACKEND":"FLASH"}'))

    def test_helper_is_registered_before_execution_for_dynamo_imports(self):
        name = "profile_test_nat_helper"
        module = types.ModuleType(name)
        spec = types.SimpleNamespace(name=name, loader=object())
        observed = {"registered": False}

        class FakeLoader:
            @staticmethod
            def exec_module(loaded_module):
                observed["registered"] = sys.modules.get(name) is loaded_module

        spec.loader = FakeLoader()
        with mock.patch.object(importlib.util, "spec_from_file_location", return_value=spec), mock.patch.object(importlib.util, "module_from_spec", return_value=module):
            self.assertIs(PROFILE.load_helper_module(), module)
        self.assertTrue(observed["registered"])
        sys.modules.pop(name, None)

    def test_natten_case_id_includes_reference_route(self):
        self.assertEqual(PROFILE.case_id(("float32", "natten_gemm", "gemm", "eager")), "float32_natten_gemm")
        self.assertEqual(PROFILE.case_id(("float32", "natten_gemm", "naive", "eager")), "float32_natten_naive")
        self.assertNotEqual(PROFILE.case_id(("float32", "natten_gemm", "gemm", "eager")), PROFILE.case_id(("float32", "natten_gemm", "naive", "eager")))

    def test_nonempty_output_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "run"
            PROFILE.ensure_fresh_output_dir(path)
            (path / "stale.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                PROFILE.ensure_fresh_output_dir(path)

    def test_workspace_paths_are_saved_relative_to_repo(self):
        path = SOURCE.parent / "results" / "sample"
        self.assertEqual(PROFILE.workspace_relative(path), "attention/results/sample")
        self.assertEqual(PROFILE.workspace_relative("/workspace/attention/results/sample"), "attention/results/sample")


if __name__ == "__main__":
    unittest.main()
