# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OpenHands adapter tests — run with NO cluster and NO real OpenHands.

Layers:
1. The lazy guard raises cleanly when OpenHands is absent.
2. The runtime implementation (warm-pod binding, no-op teardown, CmdRunAction,
   file read/write/copy, MLPerf binary reward, Gym-compatible step, and
   thread-safe namespace isolation) is unit-tested with fake OpenHands classes
   and a fake kubernetes stream.
"""

import io
import sys
import tarfile
import threading
import types
from unittest.mock import MagicMock

import pytest

from agent_sandbox_rl.adapters import openhands as adapter
from agent_sandbox_rl.handles import SandboxHandle
from agent_sandbox_rl.sources import Task


def _reset_classes():
  adapter._CLASSES = None


# --- layer 1: guard with openhands absent --------------------------------- #
def test_guard_without_openhands(monkeypatch):
  _reset_classes()
  monkeypatch.setitem(sys.modules, "openhands", None)
  monkeypatch.setitem(sys.modules, "openhands.runtime", None)
  monkeypatch.setitem(sys.modules, "openhands.runtime.base", None)
  with pytest.raises(RuntimeError, match="OpenHands"):
    adapter._build_classes()
  with pytest.raises(RuntimeError, match="OpenHands"):
    _ = adapter.FleetOpenHandsRuntime
  _reset_classes()


# --- fakes for layer 2 ---------------------------------------------------- #
class _FakeResp:
  """Minimal kubernetes stream() response for exec and tar streaming."""

  def __init__(self, stdout_text="", exit_code=0, tar_bytes=None):
    self._out = stdout_text
    self._tar_bytes = tar_bytes or b""
    self._open = True
    self.returncode = exit_code

  def is_open(self):
    if self._open:
      self._open = False
      return True
    return False

  def update(self, timeout=None):
    pass

  def peek_stdout(self):
    return bool(self._out or self._tar_bytes)

  def read_stdout(self):
    if self._tar_bytes:
      b, self._tar_bytes = self._tar_bytes, b""
      return b.decode("latin1")
    o, self._out = self._out, ""
    return o

  def peek_stderr(self):
    return False

  def read_stderr(self):
    return ""

  def write_stdin(self, data):
    pass

  def close(self):
    pass


class _FakeBaseRuntime:
  """Stand-in for openhands.runtime.base.Runtime."""

  def __init__(self, config=None, event_stream=None, sid="default", **kwargs):
    self.config = config
    self.event_stream = event_stream
    self.sid = sid


class _FakeAction:
  def __init__(self, **kwargs):
    for k, v in kwargs.items():
      setattr(self, k, v)


class _FakeCmdRunAction(_FakeAction):
  def __init__(self, command="", timeout=None, command_id=None, **kwargs):
    super().__init__(command=command, timeout=timeout, command_id=command_id, **kwargs)


class _FakeFileReadAction(_FakeAction):
  def __init__(self, path="", start_line=None, end_line=None, **kwargs):
    super().__init__(path=path, start_line=start_line, end_line=end_line, **kwargs)


class _FakeFileWriteAction(_FakeAction):
  def __init__(self, path="", content="", **kwargs):
    super().__init__(path=path, content=content, **kwargs)


class _FakeFileEditAction(_FakeAction):
  def __init__(self, path="", command="view", old_str="", new_str="", file_text="", **kwargs):
    super().__init__(path=path, command=command, old_str=old_str, new_str=new_str,
                     file_text=file_text, **kwargs)


class _FakeCmdOutputObservation:
  def __init__(self, content="", exit_code=0, command_id=None):
    self.content = content
    self.exit_code = exit_code
    self.command_id = command_id


class _FakeFileReadObservation:
  def __init__(self, content="", path=""):
    self.content = content
    self.path = path


class _FakeFileWriteObservation:
  def __init__(self, content="", path=""):
    self.content = content
    self.path = path


class _FakeFileEditObservation:
  def __init__(self, content="", path=""):
    self.content = content
    self.path = path


class _FakeErrorObservation:
  def __init__(self, content=""):
    self.content = content


def _install_fake_openhands(monkeypatch):
  def mod(name):
    m = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, m)
    return m

  mod("openhands")
  core_cfg = mod("openhands.core.config")
  core_cfg.OpenHandsConfig = lambda *a, **k: MagicMock()

  events = mod("openhands.events")
  events.EventStream = lambda sid="default": MagicMock()

  act = mod("openhands.events.action")
  act.Action = _FakeAction
  act.CmdRunAction = _FakeCmdRunAction
  act.FileReadAction = _FakeFileReadAction
  act.FileWriteAction = _FakeFileWriteAction
  act.FileEditAction = _FakeFileEditAction

  obs = mod("openhands.events.observation")
  obs.CmdOutputObservation = _FakeCmdOutputObservation
  obs.ErrorObservation = _FakeErrorObservation
  obs.FileReadObservation = _FakeFileReadObservation
  obs.FileWriteObservation = _FakeFileWriteObservation
  obs.FileEditObservation = _FakeFileEditObservation

  rt = mod("openhands.runtime")
  rt_base = mod("openhands.runtime.base")
  rt_base.Runtime = _FakeBaseRuntime

  return {
      "act": act,
      "obs": obs,
  }


@pytest.fixture
def fake_openhands(monkeypatch):
  _reset_classes()
  oh_mods = _install_fake_openhands(monkeypatch)

  fake_core = MagicMock()
  monkeypatch.setattr("kubernetes.client.ApiClient", lambda cfg: MagicMock())
  monkeypatch.setattr("kubernetes.client.CoreV1Api", lambda api=None: fake_core)

  recorded_calls = []

  def fake_stream(func, name, namespace, **kw):
    cmd = kw.get("command", [])
    cmd_str = " ".join(cmd) if isinstance(cmd, list) else str(cmd)
    recorded_calls.append({
        "pod": name,
        "namespace": namespace,
        "command": cmd_str,
        "stdin": kw.get("stdin", False),
    })
    # Echo namespace for verification when checking namespace isolation
    if "echo ns" in cmd_str:
      return _FakeResp(stdout_text=namespace, exit_code=0)
    if "test_script_success" in cmd_str:
      return _FakeResp(stdout_text="ALL TESTS PASSED", exit_code=0)
    if "test_script_failure" in cmd_str:
      return _FakeResp(stdout_text="TESTS FAILED", exit_code=1)
    if "diff --quiet" in cmd_str:
      return _FakeResp(stdout_text="", exit_code=1)  # diff exists
    return _FakeResp(stdout_text=f"executed on {name} in {namespace}", exit_code=0)

  monkeypatch.setattr("agent_sandbox_rl.adapters.openhands.stream", fake_stream)

  yield types.SimpleNamespace(mods=oh_mods, core=fake_core, calls=recorded_calls)
  _reset_classes()


def _handle(ns="rl-openhands", pod="pod-oh-1", with_ds=True, eval_script=None):
  cluster = types.SimpleNamespace(
      name="c1", namespace=ns,
      api_client=types.SimpleNamespace(configuration=object()),
      core_api=MagicMock())
  meta = {"repo": "psf/requests"}
  if with_ds:
    ds = {
        "instance_id": "req-1",
        "docker_image": "requests:test",
        "problem_statement": "Fix HTTP connection leak.",
    }
    if eval_script:
      ds["eval_script"] = eval_script
    meta["ds"] = ds

  task = Task(id="req-1", image="requests:test", metadata=meta)
  return SandboxHandle(task=task, cluster_name="c1", claim_name="claim-1",
                       sandbox_id="sb-1", pod_name=pod, hostname="sb-1",
                       pod_ip="10.0.0.2", sandbox=None, _cluster=cluster)


# --- layer 2: tests ------------------------------------------------------- #
def test_start_binds_warm_pod(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt = FleetOpenHandsRuntime(_handle(ns="rl-openhands", pod="pod-oh-1"))
  assert rt.container_name == "pod-oh-1"
  assert rt._ns == "rl-openhands"
  assert rt.handle.task.id == "req-1"


def test_close_is_noop(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt = FleetOpenHandsRuntime(_handle())
  rt.close()
  # Does not invoke any delete pod API
  assert not fake_openhands.core.delete_namespaced_pod.called


def test_run_cmd_action(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt = FleetOpenHandsRuntime(_handle(ns="test-ns", pod="pod-test"))
  act = fake_openhands.mods["act"].CmdRunAction(command="echo hello", command_id=42)
  obs = rt.run(act)

  assert isinstance(obs, fake_openhands.mods["obs"].CmdOutputObservation)
  assert obs.command_id == 42
  assert obs.exit_code == 0
  assert "pod-test" in obs.content
  assert "test-ns" in obs.content


def test_file_read_and_write(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt = FleetOpenHandsRuntime(_handle())

  # Test write
  write_act = fake_openhands.mods["act"].FileWriteAction(path="/testbed/test.py", content="print(1)")
  write_obs = rt.write(write_act)
  assert isinstance(write_obs, fake_openhands.mods["obs"].FileWriteObservation)

  # Test read
  read_act = fake_openhands.mods["act"].FileReadAction(path="/testbed/test.py")
  read_obs = rt.read(read_act)
  assert isinstance(read_obs, fake_openhands.mods["obs"].FileReadObservation)


def test_file_edit_str_replace(fake_openhands, monkeypatch):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt = FleetOpenHandsRuntime(_handle())

  # Mock read returning initial text
  monkeypatch.setattr(
      rt, "read",
      lambda a: fake_openhands.mods["obs"].FileReadObservation(content="hello world\n", path=a.path),
  )
  written = []
  monkeypatch.setattr(rt, "write", lambda a: written.append((a.path, a.content)))

  edit_act = fake_openhands.mods["act"].FileEditAction(
      path="/testbed/foo.txt", command="str_replace", old_str="world", new_str="openhands"
  )
  obs = rt.edit(edit_act)
  assert isinstance(obs, fake_openhands.mods["obs"].FileEditObservation)
  assert written == [("/testbed/foo.txt", "hello openhands\n")]


def test_compute_reward_mlperf_verifiable(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()

  # 1. Successful eval_script -> 1.0
  rt_success = FleetOpenHandsRuntime(_handle(eval_script="test_script_success"))
  assert rt_success.compute_reward() == 1.0

  # 2. Failed eval_script -> 0.0
  rt_fail = FleetOpenHandsRuntime(_handle(eval_script="test_script_failure"))
  assert rt_fail.compute_reward() == 0.0

  # 3. Default fallback (git diff exists) -> 1.0
  rt_diff = FleetOpenHandsRuntime(_handle())
  assert rt_diff.compute_reward() == 1.0


def test_get_task_instruction_and_step(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt = FleetOpenHandsRuntime(_handle())

  # Instruction from problem_statement
  assert rt.get_task_instruction() == "Fix HTTP connection leak."

  # Step command
  obs, reward, done, info = rt.step("pytest")
  assert "executed on pod-oh-1" in obs
  assert not done
  assert info["step"] == 1


def test_make_fleet_openhands_runtime(fake_openhands, tmp_path):
  tool_file = tmp_path / "custom_tool.py"
  tool_file.write_text("# custom tool")

  runtime = adapter.make_fleet_openhands_runtime(_handle(), command_files=[str(tool_file)])
  assert runtime.container_name == "pod-oh-1"
  assert str(tool_file) in runtime.commands


def test_namespace_isolation_under_concurrency(fake_openhands):
  (FleetOpenHandsRuntime,) = adapter._build_classes()
  rt_a = FleetOpenHandsRuntime(_handle(ns="ns-alpha", pod="pod-a"))
  rt_b = FleetOpenHandsRuntime(_handle(ns="ns-beta", pod="pod-b"))
  errors = []
  barrier = threading.Barrier(2)

  def worker(rt, expected_ns):
    barrier.wait()
    for _ in range(30):
      out, _code = rt._exec_in_pod("echo ns")
      if out != expected_ns:
        errors.append((expected_ns, out))

  ta = threading.Thread(target=worker, args=(rt_a, "ns-alpha"))
  tb = threading.Thread(target=worker, args=(rt_b, "ns-beta"))
  ta.start()
  tb.start()
  ta.join()
  tb.join()
  assert errors == []


def test_build_classes_thread_safe(fake_openhands):
  _reset_classes()
  results = []

  def build():
    results.append(adapter._build_classes())

  threads = [threading.Thread(target=build) for _ in range(8)]
  for t in threads:
    t.start()
  for t in threads:
    t.join()

  assert all(r is results[0] for r in results)
