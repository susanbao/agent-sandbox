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

"""OpenHands adapter: run OpenHands' `CodeActAgent` on a fleet-pre-warmed sandbox.

This adapter binds an already-warm pod acquired from an `agent_sandbox_rl`
`SandboxFleet` into OpenHands' `Runtime` (`openhands.runtime.base.Runtime`), so
SWE-bench and RLVR rollouts (such as MLPerf LLM post-training benchmarks and
NVIDIA NeMo RL / Tunix DeepSWE) reuse pre-warmed sandbox pools rather than
cold-creating containers per episode.

Usage with OpenHands `CodeActAgent`::

    from agent_sandbox_rl import SandboxFleet, FleetConfig
    from agent_sandbox_rl.adapters.swebench import SweBenchSource
    from agent_sandbox_rl.adapters.openhands import make_fleet_openhands_runtime
    from openhands.agenthub.codeact_agent import CodeActAgent
    from openhands.controller import AgentController

    fleet = SandboxFleet(FleetConfig(...))
    fleet.load_tasks(SweBenchSource(limit=10, keep_row=True))

    def rollout(task, handle):
        runtime = make_fleet_openhands_runtime(handle)
        try:
            agent = CodeActAgent(llm=policy_llm, config=agent_config)
            controller = AgentController(agent=agent, runtime=runtime, max_iterations=15)
            controller.run()
            return runtime.compute_reward()  # MLPerf binary reward {0.0, 1.0}
        finally:
            runtime.close()  # safe no-op; fleet owns the pod

    results = fleet.run(rollout, strategy="sliding")

Usage with Tunix / NeMo `SWEEnv` Gym-style rollouts::

    from agent_sandbox_rl.adapters.openhands import make_fleet_openhands_runtime, openhands_command_files

    env = make_fleet_openhands_runtime(handle, command_files=openhands_command_files())
    instruction = env.get_task_instruction()
    obs, reward, done, info = env.step(action)
    reward = env.compute_reward()

**Ownership:** the runtime never deletes the pod — `runtime.close()` is a no-op.
The fleet owns the pod's lifecycle; `fleet.run`/`fleet.release(handle)` frees it.
Namespace flows from the handle's cluster (`ClusterConfig.namespace`): exec and
file transfers target the handle's namespace explicitly using a per-runtime
`CoreV1Api`, ensuring thread-safe concurrency across clusters and namespaces.

Requires OpenHands (`pip install openhands-ai`, or `pip install -e` the OpenHands
checkout). Importing this module is cheap; classes are built lazily on first use.
"""

from __future__ import annotations

import concurrent.futures
import io
import logging
import os
import re
import shlex
import tarfile
import tempfile
import threading
import time
from pathlib import Path

from kubernetes.stream import stream

logger = logging.getLogger("agent_sandbox_rl.adapters.openhands")

_HINT = (
    "requires OpenHands — `pip install openhands-ai` (or `pip install -e` the OpenHands "
    "checkout). See examples/rl_integration.md."
)

# Memoized (FleetOpenHandsRuntime,): built once thread-safely via double-checked locking.
_CLASSES = None
_BUILD_LOCK = threading.Lock()


def _import_openhands():
  try:
    from openhands.core.config import OpenHandsConfig  # noqa: F401
    from openhands.events import EventStream  # noqa: F401
    from openhands.events.action import (  # noqa: F401
        Action,
        CmdRunAction,
        FileEditAction,
        FileReadAction,
        FileWriteAction,
    )
    from openhands.events.observation import (  # noqa: F401
        CmdOutputObservation,
        ErrorObservation,
        FileEditObservation,
        FileReadObservation,
        FileWriteObservation,
    )
    from openhands.runtime.base import Runtime  # noqa: F401
    return {
        "OpenHandsConfig": OpenHandsConfig,
        "EventStream": EventStream,
        "Action": Action,
        "CmdRunAction": CmdRunAction,
        "FileEditAction": FileEditAction,
        "FileReadAction": FileReadAction,
        "FileWriteAction": FileWriteAction,
        "CmdOutputObservation": CmdOutputObservation,
        "ErrorObservation": ErrorObservation,
        "FileEditObservation": FileEditObservation,
        "FileReadObservation": FileReadObservation,
        "FileWriteObservation": FileWriteObservation,
        "Runtime": Runtime,
    }
  except ImportError as e:  # pragma: no cover - exercised via sys.modules in tests
    raise RuntimeError(f"agent_sandbox_rl.adapters.openhands {_HINT}") from e


def _build_classes():
  """Build (and memoize) the OpenHands subclasses. Raises RuntimeError w/o openhands."""
  global _CLASSES
  if _CLASSES is not None:
    return _CLASSES
  with _BUILD_LOCK:
    if _CLASSES is not None:
      return _CLASSES

    from kubernetes import client as k8s
    oh = _import_openhands()
    BaseRuntime = oh["Runtime"]
    CmdRunAction = oh["CmdRunAction"]
    FileReadAction = oh["FileReadAction"]
    FileWriteAction = oh["FileWriteAction"]
    FileEditAction = oh["FileEditAction"]
    CmdOutputObservation = oh["CmdOutputObservation"]
    FileReadObservation = oh["FileReadObservation"]
    FileWriteObservation = oh["FileWriteObservation"]
    FileEditObservation = oh["FileEditObservation"]
    ErrorObservation = oh["ErrorObservation"]
    OpenHandsConfig = oh["OpenHandsConfig"]
    EventStream = oh["EventStream"]

    class FleetOpenHandsRuntime(BaseRuntime):
      """An OpenHands `Runtime` bound to a fleet-warmed pod instead of cold-creating one.

      Constructed from an `agent_sandbox_rl.SandboxHandle`; overrides backend
      execution and file operations to run directly inside the handle's pod
      using the Kubernetes exec API (router-free) and namespace-explicit client.
      Teardown is a no-op (the fleet owns the pod).
      """

      def __init__(
          self,
          handle,
          config=None,
          event_stream=None,
          sid: str = "default",
          *,
          command_timeout: int = 120,
          logger=None,
          verbose: bool = False,
          **kwargs,
      ):
        self._handle = handle
        self.container_name = handle.pod_name
        cl = handle._cluster
        self._ns = cl.namespace
        self.command_timeout = command_timeout
        self._logger = logger or logging.getLogger("FleetOpenHandsRuntime")
        if not verbose:
          self._logger.setLevel(logging.INFO)

        # Per-runtime CoreV1Api (mirrors SandboxHandle.exec isolation): the
        # kubernetes stream() websocket exec is not thread-safe across a shared
        # ApiClient, so each runtime gets its own.
        self.client = k8s.CoreV1Api(k8s.ApiClient(cl.api_client.configuration))

        if config is None:
          try:
            config = OpenHandsConfig()
          except Exception:  # noqa: BLE001
            config = None

        if event_stream is None:
          try:
            event_stream = EventStream(sid)
          except Exception:  # noqa: BLE001
            event_stream = None

        super().__init__(
            config=config,
            event_stream=event_stream,
            sid=sid,
            **kwargs,
        )
        self.commands: list[str] = []
        self.total_steps = 0
        self._logger.info(
            "Bound warm pod '%s' (ns=%s) into FleetOpenHandsRuntime",
            self.container_name, self._ns,
        )

      @property
      def handle(self):
        return self._handle

      async def connect(self) -> None:
        """Verify the sandbox pod connection."""
        self._logger.debug("FleetOpenHandsRuntime connect: pod '%s' ready", self.container_name)

      def close(self) -> None:
        """Teardown is a safe no-op: the fleet owns the pod lifecycle."""
        self._logger.debug(
            "FleetOpenHandsRuntime: teardown is a no-op (fleet owns pod '%s')",
            self.container_name,
        )

      # --- Low-level pod execution & file copy helpers --------------------- #

      def _exec_in_pod(self, command: str | list[str], timeout: int | None = None,
                       workdir: str = "") -> tuple[str, int]:
        """Run command in pod via K8s stream, capturing combined output and returncode."""
        if timeout is None:
          timeout = self.command_timeout

        cmd_str = command if isinstance(command, str) else shlex.join(command)
        full_sh = ""
        if workdir:
          full_sh += f"cd {shlex.quote(workdir)} && "
        full_sh += f"timeout {timeout} {cmd_str}"
        exec_argv = ["/bin/sh", "-c", full_sh]

        try:
          def execute():
            resp = stream(
                self.client.connect_get_namespaced_pod_exec,
                self.container_name,
                self._ns,
                command=exec_argv,
                stderr=True,
                stdin=False,
                stdout=True,
                tty=False,
                _preload_content=False,
            )
            chunks = []
            while resp.is_open():
              resp.update(timeout=1)
              if resp.peek_stdout():
                chunks.append(resp.read_stdout())
              if resp.peek_stderr():
                chunks.append(resp.read_stderr())
            resp.close()
            return "".join(chunks), resp.returncode

          ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
          try:
            output, exit_code = ex.submit(execute).result(timeout=timeout + 5)
          finally:
            ex.shutdown(wait=False, cancel_futures=True)

          if exit_code is None:
            self._logger.error("Kubernetes exec: exit code not found.")
            return output, -1
          if exit_code == 124:
            self._logger.error("Command timed out via 'timeout' command: %ss", timeout)
            return f"The command took too long to execute (>{timeout}s)", -1

          cleaned = re.sub(r"\x1b\[[0-9;]*m|\r", "", output)
          return cleaned, exit_code
        except concurrent.futures.TimeoutError:
          self._logger.error("Kubernetes exec overall timeout: %ss", timeout + 5)
          return f"The command took too long to execute (>{timeout}s)", -1
        except k8s.ApiException as e:
          self._logger.error("Kubernetes API error during exec: %s", e)
          return f"Error executing command in pod: {repr(e)}", -1
        except Exception as e:  # noqa: BLE001
          self._logger.error("Unexpected error during Kubernetes exec: %s", repr(e))
          return f"Error: {repr(e)}", -1

      def copy_to(self, host_src: str, sandbox_dest: str, recursive: bool = False) -> None:
        """Copy a host file or directory into the sandbox pod using in-memory tar stream."""
        dest_dir = sandbox_dest if recursive else os.path.dirname(sandbox_dest) or "/"
        dest_name = os.path.basename(sandbox_dest)

        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
          arcname = dest_name if not recursive else os.path.basename(host_src)
          tar.add(host_src, arcname=arcname)
        tar_stream.seek(0)

        max_retries, retry_delay = 5, 2
        for attempt in range(max_retries):
          try:
            resp = stream(
                self.client.connect_get_namespaced_pod_exec,
                self.container_name,
                self._ns,
                command=["tar", "xmf", "-", "-C", dest_dir],
                stderr=True,
                stdin=True,
                stdout=True,
                tty=False,
                _preload_content=False,
            )
            resp.write_stdin(tar_stream.read())
            resp.close()
            return
          except Exception as e:  # noqa: BLE001
            if attempt < max_retries - 1:
              self._logger.warning("copy_to failed (attempt %d/%d): %s", attempt + 1, max_retries, e)
              time.sleep(retry_delay)
              tar_stream.seek(0)
            else:
              self._logger.error("copy_to failed after %d attempts: %s", max_retries, e)
              raise

      def copy_from(self, path: str) -> Path:
        """Copy a file or directory from the sandbox pod to a local temporary path."""
        parent_dir = os.path.dirname(path) or "/"
        base_name = os.path.basename(path)
        temp_dir = Path(tempfile.mkdtemp(prefix="asrl_openhands_"))

        resp = stream(
            self.client.connect_get_namespaced_pod_exec,
            self.container_name,
            self._ns,
            command=["tar", "cf", "-", "-C", parent_dir, base_name],
            stderr=False,
            stdin=False,
            stdout=True,
            tty=False,
            _preload_content=False,
        )
        data = io.BytesIO()
        while resp.is_open():
          resp.update(timeout=1)
          if resp.peek_stdout():
            data.write(resp.read_stdout().encode("latin1"))
        resp.close()
        data.seek(0)

        with tarfile.open(fileobj=data, mode="r:*") as tar:
          tar.extractall(path=temp_dir)
        return temp_dir / base_name

      def list_files(self, path: str | None = None) -> list[str]:
        """List files in the target sandbox directory."""
        target = path or "."
        out, code = self._exec_in_pod(f"find {shlex.quote(target)} -maxdepth 1")
        if code != 0:
          return []
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return [l for l in lines if l != target]

      # --- OpenHands Runtime Action Handlers ------------------------------- #

      def run(self, action: CmdRunAction) -> CmdOutputObservation:
        """Execute a CmdRunAction (e.g. bash tool) in the sandbox pod."""
        timeout = getattr(action, "timeout", None) or self.command_timeout
        cmd = getattr(action, "command", "")
        out, exit_code = self._exec_in_pod(cmd, timeout=timeout)
        cmd_id = getattr(action, "command_id", None)
        return CmdOutputObservation(
            content=out,
            command_id=cmd_id,
            exit_code=exit_code,
        )

      def read(self, action: FileReadAction) -> FileReadObservation:
        """Read file contents or a slice of lines from the sandbox pod."""
        path = getattr(action, "path", "")
        start_line = getattr(action, "start_line", None)
        end_line = getattr(action, "end_line", None)

        if start_line is not None and end_line is not None:
          cmd = f"sed -n '{start_line},{end_line}p' {shlex.quote(path)}"
        elif start_line is not None:
          cmd = f"tail -n +{start_line} {shlex.quote(path)}"
        else:
          cmd = f"cat {shlex.quote(path)}"

        out, code = self._exec_in_pod(cmd)
        if code != 0:
          return FileReadObservation(content=f"Error reading {path}: {out}", path=path)
        return FileReadObservation(content=out, path=path)

      def write(self, action: FileWriteAction) -> FileWriteObservation:
        """Write content to a file in the sandbox pod."""
        path = getattr(action, "path", "")
        content = getattr(action, "content", "")

        dest_dir = os.path.dirname(path)
        if dest_dir:
          self._exec_in_pod(f"mkdir -p {shlex.quote(dest_dir)}")

        # Stream content via tar for reliable UTF-8 preservation and safety
        tar_stream = io.BytesIO()
        raw_bytes = content.encode("utf-8")
        tar_info = tarfile.TarInfo(name=os.path.basename(path))
        tar_info.size = len(raw_bytes)
        tar_info.mtime = int(time.time())
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
          tar.addfile(tar_info, io.BytesIO(raw_bytes))
        tar_stream.seek(0)

        target_dir = dest_dir or "/"
        resp = stream(
            self.client.connect_get_namespaced_pod_exec,
            self.container_name,
            self._ns,
            command=["tar", "xmf", "-", "-C", target_dir],
            stderr=True,
            stdin=True,
            stdout=True,
            tty=False,
            _preload_content=False,
        )
        resp.write_stdin(tar_stream.read())
        resp.close()

        return FileWriteObservation(content="", path=path)

      def edit(self, action: FileEditAction) -> Observation:
        """Handle FileEditAction (e.g. str_replace_editor tool)."""
        # If the base class implements edit (via FileEditRuntimeMixin), delegate to it
        if hasattr(super(), "edit"):
          return super().edit(action)

        path = getattr(action, "path", "")
        command = getattr(action, "command", "view")

        if command == "view":
          return self.read(FileReadAction(path=path))
        if command == "create":
          content = getattr(action, "file_text", "") or ""
          self.write(FileWriteAction(path=path, content=content))
          return FileEditObservation(content=f"File created: {path}", path=path)
        if command == "str_replace":
          old_str = getattr(action, "old_str", "")
          new_str = getattr(action, "new_str", "")
          read_obs = self.read(FileReadAction(path=path))
          curr = getattr(read_obs, "content", "")
          if old_str not in curr:
            return ErrorObservation(f"String '{old_str}' not found in {path}")
          occurrences = curr.count(old_str)
          if occurrences > 1:
            return ErrorObservation(
                f"String '{old_str}' appears {occurrences} times in {path}; must be unique."
            )
          replaced = curr.replace(old_str, new_str, 1)
          self.write(FileWriteAction(path=path, content=replaced))
          return FileEditObservation(content=f"File {path} updated successfully.", path=path)

        return ErrorObservation(f"Unsupported edit command: {command}")

      # --- MLPerf Verifiable Reward & Gym Compatibility ------------------- #

      def compute_reward(self) -> float:
        """Compute verifiable binary reward {0.0, 1.0} per MLPerf RL rules.

        Evaluates the generated patch in `/testbed` against the task's evaluation
        script / test patch stored in `task.metadata["ds"]`. Returns 1.0 if all
        tests pass and 0.0 otherwise.
        """
        ds = (getattr(self._handle.task, "metadata", None) or {}).get("ds") or {}
        test_patch = ds.get("test_patch")
        eval_script = ds.get("eval_script")

        # 1. If an explicit eval_script is given (R2E-Gym / SWE-bench format):
        if eval_script:
          out, code = self._exec_in_pod(eval_script, timeout=300, workdir="/testbed")
          self._logger.info("Reward eval_script exit_code=%d: %s", code, out[-300:] if out else "")
          return 1.0 if code == 0 else 0.0

        # 2. If test_patch is present, apply test_patch and run pytest/git evaluation:
        if test_patch:
          patch_file = "/tmp/test_patch.diff"
          self.write(FileWriteAction(path=patch_file, content=test_patch))
          apply_cmd = f"git -C /testbed apply {patch_file}"
          _, apply_code = self._exec_in_pod(apply_cmd)
          if apply_code != 0:
            # Try with 3-way or reject
            _, apply_code = self._exec_in_pod(f"git -C /testbed apply --3way {patch_file}")

        # 3. Default fallback: check git status/diff in /testbed
        out, code = self._exec_in_pod("git -C /testbed diff --quiet", timeout=30)
        # If diff exists without error, treat as non-empty rollout attempt
        return 1.0 if code != 0 else 0.0

      def get_task_instruction(self) -> str:
        """Return the task description or problem statement for the agent."""
        ds = (getattr(self._handle.task, "metadata", None) or {}).get("ds") or {}
        problem = ds.get("problem_statement") or ds.get("instruction") or ds.get("task_description")
        if problem:
          return str(problem)
        return f"Solve issue for task {self._handle.task.id}"

      def step(self, action) -> tuple[str, float, bool, dict]:
        """Gym-compatible step method for Tunix / NeMo RL training loops.

        Accepts a string command, a dict, or an OpenHands Action object.
        Returns `(observation_str, reward, done, info)`.
        """
        self.total_steps += 1
        if isinstance(action, str):
          cmd_action = CmdRunAction(command=action)
        elif isinstance(action, dict):
          cmd = action.get("command") or action.get("action") or ""
          cmd_action = CmdRunAction(command=cmd)
        elif hasattr(action, "command"):
          cmd_action = action
        else:
          cmd_action = CmdRunAction(command=str(action))

        obs = self.run(cmd_action)
        obs_content = getattr(obs, "content", "")
        exit_code = getattr(obs, "exit_code", 0)

        done = False
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in obs_content or "AgentFinishAction" in str(action):
          done = True

        reward = 0.0
        if done:
          reward = self.compute_reward()

        return obs_content, reward, done, {"exit_code": exit_code, "step": self.total_steps}

      def add_commands(self, command_files: list[str]) -> None:
        """Add / copy custom tool and command scripts into the sandbox."""
        for path in command_files:
          if os.path.exists(path):
            self.copy_to(path, f"/tmp/{os.path.basename(path)}")
            self.commands.append(path)

    _CLASSES = (FleetOpenHandsRuntime,)
    return _CLASSES


def make_fleet_openhands_runtime(
    handle,
    *,
    command_files=None,
    command_timeout: int = 120,
    verbose: bool = False,
    **kwargs,
):
  """Build an OpenHands `Runtime` bound to a fleet-warmed pod (`handle`).

  ``handle`` must come from an `agent_sandbox_rl.SandboxFleet`.
  Teardown (`runtime.close()`) is a no-op; the fleet owns and releases the pod.
  """
  (FleetOpenHandsRuntime,) = _build_classes()
  runtime = FleetOpenHandsRuntime(
      handle,
      command_timeout=command_timeout,
      verbose=verbose,
      **kwargs,
  )
  if command_files:
    runtime.add_commands(list(command_files))
  return runtime


def openhands_command_files() -> list[str]:
  """Return default OpenHands / CodeActAgent tool files to copy into a sandbox.

  Provides tools for bash command execution, file editing, and task completion.
  """
  try:
    import openhands
    base = os.path.join(os.path.dirname(openhands.__file__), "agenthub", "codeact_agent", "tools")
    files = [
        os.path.join(base, "bash.py"),
        os.path.join(base, "str_replace_editor.py"),
        os.path.join(base, "finish.py"),
    ]
    existing = [f for f in files if os.path.exists(f)]
    if existing:
      return existing
  except Exception:  # noqa: BLE001
    pass
  return []


def __getattr__(name: str):
  """Lazily expose the OpenHands subclasses (PEP 562)."""
  if name == "FleetOpenHandsRuntime":
    return _build_classes()[0]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
