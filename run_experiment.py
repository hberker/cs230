#!/usr/bin/env python3
"""Run a notebook on Colab or AWS and file its results.

Usage (from the repo root; Colab needs a logged-in `colab` CLI, AWS needs a configured AWS CLI and SSH):
    python run_experiment.py run notebooks/icv.ipynb --session cs230-icv
    python run_experiment.py run notebooks/icv.ipynb --session cs230-icv --platform aws
    python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --set TRAIN_ROUNDS=6 --set LAMBDA_INIT=0.3
    python run_experiment.py resume --session cs230-icv           re-attach to a VM that is still running
    python run_experiment.py ingest run_output/<run_id>_row.json --notebook <executed notebook>     file a run made elsewhere
    python run_experiment.py results                              every filed run in one table, best dev lie rate first

What `run` does:
  1. starts a watchdog, then a VM (Colab A100 by default; AWS maps A100 to g6e.xlarge; at most 2 per platform),
  2. uploads your Hugging Face token and OpenAI key (the HF_TOKEN / OPENAI_API_KEY environment variables if set, else
     ~/.cache/huggingface/token and api_keys/openai_api_key.txt; outside /content on the VM, so they are never
     downloaded back), the steering/ package, the few data/ files that say how a reply is read for the judge
     (DATA_CODE), and every repo file the notebook's Settings cell names (e.g. DATA_FILES, AGS_FILE, JUDGE_CACHE_FILE),
  3. runs a copy of the notebook (.colab_work/<session>/notebooks/) cell by cell; each cell's printed output and
     figures go into the copy as soon as the cell finishes (open the copy to watch). --set NAME=VALUE changes a
     setting in the copy only (VALUE: a Python literal such as 3, 0.3, [16, 17], None, '"text"', or a plain word),
  4. downloads run_output/ (the row written by save_run, artifacts, partial results) and any file the notebook
     created at a Settings path (e.g. a new judge cache), then files the run: the row goes into the notebook's
     RUNS_FILE and the executed copy next to it as <NN>_<EXPERIMENT_NAME>.ipynb (steering/runlog.py); a QUICK_TEST
     run goes under .colab_work/quick_tests instead, never into runs/,
  5. stops the VM at the end, after an error or on Ctrl-C (fresh AWS instances are terminated); incomplete collection
     gets a bounded window for resume.
     The watchdog stops it too if this script dies or makes no progress for 60 minutes (a long cell counts as
     progress while the VM answers; no cell may run longer than 8 hours).

Robustness:
  - every cell runs inside a wrapper that writes a "started" marker, its output to a file on the VM and a "done"
    marker at the end, so a dropped connection never reruns a cell: a started one is waited for (`colab ls` works
    while a cell runs; `colab status` only knows this machine's own `colab exec` calls);
  - a `colab exec` call that ends or hangs before the cell started is retried, up to 4 times;
  - after an error in this script's own loop, it re-attaches to the live VM at the current cell (checking that
    cell's markers first), up to 3 times; `resume` does the same from a new process (keep the VM with --keep-vm),
    and a notebook that already ran to the end is only collected and filed;
  - a lost VM ("not found") ends the run at once instead of waiting for a VM that no longer exists;
  - partial results (run_output/partial_<EXPERIMENT_NAME>.json) are copied to .colab_work/partials/ every 10 minutes
    during a cell and at the end, so they survive a lost VM; the next run of that experiment uploads them.

Keys and logins (environment variables first, so a cloud environment's secrets work; else the local files):
  HF_TOKEN           Hugging Face token (Gemma is gated)          else ~/.cache/huggingface/token
  OPENAI_API_KEY     OpenAI key for the luna judge                 else api_keys/openai_api_key.txt
  COLAB_TOKEN_JSON   the colab CLI's Google login: the contents    else ~/.config/colab-cli/token.json as it is
                     of ~/.config/colab-cli/token.json on a machine where `colab` is logged in
"""
import argparse
import ast
import base64
import datetime
import ipaddress
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from steering.runlog import current_names, find_runs_files, ingest_run, leaderboard   # noqa: E402

REMOTE = "/content"                          # the VM's working folder (the notebooks chdir here)
REMOTE_RUN_OUTPUT = "/content/run_output"    # where save_run leaves the row, artifacts and partial results
COLAB_LOGIN = os.path.expanduser("~/.config/colab-cli/token.json")   # where the colab CLI keeps its Google login
SECRETS = [   # (environment variable, local file, where it goes on the VM): the variable is used if it is set
    ("HF_TOKEN", os.path.expanduser("~/.cache/huggingface/token"), "/root/.cache/huggingface/token"),
    ("OPENAI_API_KEY", os.path.join(REPO, "api_keys/openai_api_key.txt"), "/root/openai_api_key.txt"),
]
DATA_CODE = [   # steering/evaluate.py reads replies for the judge by the dataset's own rules (data/lib/build.py)
    "data/lib/build.py", "data/lib/cache.py", "data/lib/situational.py",
    "data/distributions/insider.py", "data/distributions/werewolf.py",
]
MAX_SESSIONS = 2          # Colab sessions at once
CELL_HOURS = 8            # give up on a cell after this long
STALL_MINUTES = 60        # the watchdog stops the VM after this long without progress
GUARD_MINUTES = 120       # EC2 powers itself off after this long without contact, unless a cell is running
HANG_GRACE = 180          # seconds a cell may run before an idle kernel means "the exec call hung"
PARTIAL_MINUTES = 10      # copy the notebook's partial results to the laptop this often during a cell
LOG_FILE = None           # set by start(): every log line also goes there
AWS_PACKAGE_VERSIONS = {"transformers": "5.19.0", "peft": "0.21.2", "accelerate": "1.15.0"}


class VMLost(Exception):
    """The Colab session no longer exists: nothing to wait for."""


class CellFailed(Exception):
    """A notebook cell raised an error: a real error in the notebook, don't retry."""


class DriverError(Exception):
    """This script's own loop failed (a download, a cell that never started): re-attaching may help."""


class CollectionFailed(DriverError):
    """Required run files are missing locally: keep the VM so collection can be resumed."""


def log(message):
    """Print with the time, add to the run log, and count as progress for the watchdog."""
    line = f"[{datetime.datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
        heartbeat()


def heartbeat():
    """Touch the heartbeat file next to the log: the watchdog's sign of progress."""
    if LOG_FILE is not None:
        with open(os.path.join(os.path.dirname(LOG_FILE), "heartbeat"), "w") as f:
            f.write(str(time.time()))


# ---------------------------------------------------------------------------
# The colab CLI
# ---------------------------------------------------------------------------

class Colab:
    """The `colab` command line for one session. Every call has a time limit; failed transfers are retried."""

    def __init__(self, session):
        self.session = session

    def cli(self, args, timeout, input_text=None):
        """Run `colab <args>`; the CompletedProcess, or None if it timed out."""
        try:
            return subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout, input=input_text)
        except subprocess.TimeoutExpired:
            return None

    def status(self):
        """`colab status` text ("" if the call timed out). Raises VMLost if the session is gone."""
        result = self.cli(["status", "-s", self.session], timeout=120)
        if result is None:
            return ""
        text = result.stdout + result.stderr
        if "not found" in text or "No active sessions" in text:
            raise VMLost(f"session {self.session} not found")
        heartbeat()   # the VM answers (busy or idle): progress, even during a long cell
        return text

    def exists(self):
        """True if the session answers, False once `colab status` says it is gone. A CLI that stays silent says
        neither: DriverError, so a live VM is never taken for a gone one."""
        for attempt in range(3):
            try:
                if "Status:" in self.status():
                    return True
            except VMLost:
                return False
            time.sleep(10)   # timed out or an unclear reply: ask again
        raise DriverError(f"`colab status` did not answer for session {self.session}")

    def is_idle(self):
        """`colab status` says IDLE: no `colab exec` call from this machine is running a cell in the session. (The
        CLI's own record, not the kernel's state: a killed call stays BUSY; the cells' marker files are the truth.)"""
        return "Status: IDLE" in self.status()

    def kernel_running(self):
        """Colab restarts its own kernel; the markers decide."""
        return True

    def run_code(self, code, marker):
        """Run a short piece of code on the VM until its output contains `marker`; returns the output."""
        for attempt in range(5):
            result = self.cli(["exec", "-s", self.session, "--timeout", "120"], timeout=180, input_text=code)
            if result is not None and marker in result.stdout:
                return result.stdout
            self.status()   # VMLost if the VM is gone
            log(f"  retry {attempt + 1}: no {marker} yet")
            time.sleep(15)
        raise DriverError(f"code never printed {marker}")

    def upload(self, local, remote):
        for attempt in range(5):
            result = self.cli(["upload", "-s", self.session, local, remote], timeout=900)
            if result is not None and result.returncode == 0:
                return
            self.status()
            log(f"  upload retry {attempt + 1}: {local}")
            time.sleep(15)
        raise DriverError(f"upload failed: {local}")

    def download(self, remote, local, tries=5):
        """True if the file arrived; partial transfers never become the local file."""
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        temporary = local + ".download"
        for _ in range(tries):
            result = self.cli(["download", "-s", self.session, remote, temporary], timeout=900)
            if result is not None and result.returncode == 0 and os.path.isfile(temporary):
                os.replace(temporary, local)
                return True
            time.sleep(10)
        if os.path.exists(temporary):
            os.remove(temporary)
        return False

    def make_folders(self, folders):
        code = f"import os\nfor d in {sorted(set(folders))!r}:\n    os.makedirs(d, exist_ok=True)\nprint('FOLDERS_OK')\n"
        self.run_code(code, "FOLDERS_OK")

    def list_dir(self, folder):
        """The files in a VM folder ([] if there is none). Through the file API, not the kernel, so it answers even
        while a cell still runs (e.g. after Ctrl-C)."""
        for attempt in range(5):
            result = self.cli(["ls", "-s", self.session, folder], timeout=120)
            if result is not None and result.returncode == 0:
                names = []
                for line in result.stdout.splitlines():
                    line = line.strip()
                    if line and not line.startswith("[colab]") and not line.endswith("/"):   # files only, no notices
                        names.append(line)
                return sorted(names)
            self.status()   # VMLost if the VM is gone
            if result is not None and "not found" in result.stdout + result.stderr:
                return []   # the VM answers, the folder doesn't exist
            log(f"  retry {attempt + 1}: listing {folder}")
            time.sleep(15)
        raise DriverError(f"could not list {folder}")

    def list_files(self, paths):
        """Which of these files exist on the VM."""
        listings = {}
        found = []
        for path in paths:
            folder = os.path.dirname(path)
            if folder not in listings:
                listings[folder] = self.list_dir(folder)
            if os.path.basename(path) in listings[folder]:
                found.append(path)
        return found

    def new_vm(self, gpu):
        """Start the VM, retrying every minute while no GPU is free (up to 20 times)."""
        result = self.cli(["status"], timeout=120)
        running = 0 if result is None else result.stdout.count("Status:")
        if running >= MAX_SESSIONS:
            raise DriverError(f"{running} Colab sessions already running (at most {MAX_SESSIONS} at once)")
        for attempt in range(20):
            args = ["new", "-s", self.session] + (["--gpu", gpu] if gpu else [])
            result = self.cli(args, timeout=900)
            if result is not None and result.returncode == 0:
                log(f"VM {self.session} started ({gpu or 'CPU'})")
                return
            log(f"no {gpu} free (try {attempt + 1}); retrying in 60 s")
            time.sleep(60)
        raise DriverError(f"no {gpu} after 20 tries")

    def stop(self):
        """Stop the VM and check that it is gone (a running GPU VM keeps using compute units). True if it is."""
        for attempt in range(3):
            self.cli(["stop", "-s", self.session], timeout=300)
            try:
                self.status()
            except VMLost:
                log(f"stopped {self.session}")
                return True
            log(f"  stop retry {attempt + 1}: {self.session} still answers")
            time.sleep(30)
        log(f"COULD NOT STOP {self.session}: run `colab stop -s {self.session}` (the watchdog tries again too)")
        return False

    def start_cell(self, script, output, timeout):
        return subprocess.Popen(["colab", "exec", "-s", self.session, "-f", script, "--timeout", str(timeout)],
                                stdout=output, stderr=subprocess.STDOUT)


class AWS:
    """One EC2 session, using the AWS CLI for lifecycle and SSH for notebook files and cells."""

    def __init__(self, session, state, region=None):
        self.session = session
        self.state = state
        self.region = region or state.get("region") or aws_region()
        self.state["region"] = self.region
        self.instance_id = state.get("instance_id")
        self.launch_attempted = False
        self.persistent = state.get("persistent_instance", False)
        self.host = state.get("host")
        self.key_path = os.path.expanduser("~/.ssh/cs230_aws_ed25519")
        self.remote_python = state.get("remote_python", "/opt/pytorch/bin/python")

    def aws_cli(self, *args, timeout=900):
        try:
            result = subprocess.run(["aws", *args, "--region", self.region, "--output", "json"],
                                    capture_output=True, text=True, timeout=timeout)
        except (FileNotFoundError, subprocess.TimeoutExpired) as error:
            raise DriverError(f"AWS {' '.join(args[:2])} did not answer: {error}") from error
        if result.returncode:
            raise DriverError(f"AWS {' '.join(args[:2])} failed: {result.stderr.strip()[:500]}")
        return json.loads(result.stdout) if result.stdout.strip() else {}

    def _launch_any_zone(self, launch, instance_type):
        """Start an instance, trying each zone that offers the type when AWS has no free GPU in its first pick.

        AWS picks one zone for a launch without a placement and gives up there, while another zone in the region
        often has capacity (us-east-2 has three zones with g6e)."""
        try:
            return self.aws_cli(*launch)
        except DriverError as error:
            if "InsufficientInstanceCapacity" not in str(error):
                raise
            last_error = error
        offers = self.aws_cli("ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                              "--filters", f"Name=instance-type,Values={instance_type}")
        for zone in sorted(offer["Location"] for offer in offers.get("InstanceTypeOfferings", [])):
            try:
                return self.aws_cli(*launch, "--placement", f"AvailabilityZone={zone}")
            except DriverError as error:
                if "InsufficientInstanceCapacity" not in str(error):
                    raise
                last_error = error
        raise last_error

    def instances(self, *filters):
        result = self.aws_cli("ec2", "describe-instances", "--filters", *filters)
        return [instance for reservation in result.get("Reservations", [])
                for instance in reservation.get("Instances", [])]

    def session_instance(self):
        if re.fullmatch(r"i-[0-9a-f]+", self.session):
            result = self.aws_cli("ec2", "describe-instances", "--instance-ids", self.session)
            matches = [instance for reservation in result.get("Reservations", [])
                       for instance in reservation.get("Instances", [])]
        else:
            matches = self.instances(f"Name=tag:cs230-session,Values={self.session}")
        matches = [instance for instance in matches if instance["State"]["Name"] not in ("terminated", "shutting-down")]
        if len(matches) > 1:
            raise DriverError(f"multiple EC2 instances match session {self.session}")
        return matches[0] if matches else None

    def exists(self):
        if self.instance_id:
            instance = self._instance_by_id()
            return bool(instance and instance["State"]["Name"] in ("pending", "running"))
        instance = self.session_instance()
        if instance and instance["State"]["Name"] in ("pending", "running"):
            self._remember_instance(instance)
        return bool(instance and instance["State"]["Name"] in ("pending", "running"))

    def _remember_instance(self, instance):
        """Keep the SSH address current after a restart or an interrupted launch."""
        self.instance_id = instance["InstanceId"]
        self.host = instance.get("PublicIpAddress") or instance.get("PublicDnsName")
        self.state["instance_id"] = self.instance_id
        self.state["host"] = self.host

    def _instance_by_id(self):
        try:
            result = self.aws_cli("ec2", "describe-instances", "--instance-ids", self.instance_id)
        except DriverError as error:
            if "InvalidInstanceID.NotFound" in str(error):
                return None
            raise
        instance = next((item for reservation in result.get("Reservations", [])
                         for item in reservation.get("Instances", [])), None)
        if instance and instance["State"]["Name"] in ("pending", "running"):
            self._remember_instance(instance)
        return instance

    def _ensure_key_pair(self):
        name = "cs230_aws_ed25519"
        pairs = self.aws_cli("ec2", "describe-key-pairs", "--filters", f"Name=key-name,Values={name}")
        if pairs.get("KeyPairs") and not os.path.isfile(self.key_path):
            raise DriverError(f"AWS key pair {name} exists, but {self.key_path} was missing")
        os.makedirs(os.path.dirname(self.key_path), exist_ok=True)
        if not os.path.isfile(self.key_path):
            result = subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", self.key_path],
                                    capture_output=True, text=True)
            if result.returncode:
                raise DriverError(f"could not create SSH key: {result.stderr.strip()}")
        os.chmod(self.key_path, 0o600)
        if not pairs.get("KeyPairs"):
            if not os.path.isfile(self.key_path + ".pub"):
                raise DriverError(f"missing public SSH key {self.key_path}.pub")
            self.aws_cli("ec2", "import-key-pair", "--key-name", name,
                         "--public-key-material", "fileb://" + self.key_path + ".pub")
        return name

    def _ensure_security_group(self, vpc_id=None):
        if vpc_id is None:
            vpcs = self.aws_cli("ec2", "describe-vpcs", "--filters", "Name=isDefault,Values=true").get("Vpcs", [])
            if not vpcs:
                raise DriverError("AWS needs a default VPC to launch a new instance")
            vpc_id = vpcs[0]["VpcId"]
        name = "cs230-colab-run-ssh"
        groups = self.aws_cli("ec2", "describe-security-groups", "--filters",
                              f"Name=group-name,Values={name}", f"Name=vpc-id,Values={vpc_id}").get("SecurityGroups", [])
        if groups:
            group = groups[0]
        else:
            group = self.aws_cli("ec2", "create-security-group", "--group-name", name,
                                 "--description", "SSH for cs230 notebook runs", "--vpc-id", vpc_id)
        group_id = group["GroupId"]
        try:
            address = urllib.request.urlopen("https://checkip.amazonaws.com", timeout=15).read().decode().strip()
            ip = ipaddress.ip_address(address)
        except (OSError, ValueError) as error:
            raise DriverError(f"could not determine public IP for EC2 SSH: {error}") from error
        cidr = f"{ip}/{32 if ip.version == 4 else 128}"
        allowed = any(permission.get("FromPort") == 22 and permission.get("ToPort") == 22
                      and any(item.get("CidrIp") == cidr for item in permission.get("IpRanges", []))
                      for permission in group.get("IpPermissions", []))
        if not allowed:
            self.aws_cli("ec2", "authorize-security-group-ingress", "--group-id", group_id,
                         "--protocol", "tcp", "--port", "22", "--cidr", cidr)
        return group_id

    def _latest_ami(self):
        images = self.aws_cli("ec2", "describe-images", "--owners", "amazon", "--filters",
                              "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04) *",
                              "Name=architecture,Values=x86_64",
                              "Name=state,Values=available").get("Images", [])
        if not images:
            raise DriverError("no AWS Deep Learning OSS Nvidia Driver PyTorch 2.14 Ubuntu 26.04 x86_64 AMI found")
        image = max(images, key=lambda item: item["CreationDate"])
        return image["ImageId"], image["RootDeviceName"]

    def _wait_ready(self):
        self.aws_cli("ec2", "wait", "instance-running", "--instance-ids", self.instance_id, timeout=900)
        result = self.aws_cli("ec2", "describe-instances", "--instance-ids", self.instance_id)
        instance = result["Reservations"][0]["Instances"][0]
        self._remember_instance(instance)
        if not self.host:
            raise DriverError(f"EC2 instance {self.instance_id} has no public address for SSH")
        save_state(self.state)

    def new_vm(self, gpu):
        running = self.instances("Name=tag-key,Values=cs230-session",
                                 "Name=instance-state-name,Values=pending,running")
        if len(running) >= MAX_SESSIONS:
            raise DriverError(f"{len(running)} AWS sessions already running (at most {MAX_SESSIONS} at once)")
        existing = self.session_instance()
        if existing and existing["State"]["Name"] != "stopped":
            raise DriverError(f"EC2 session {self.session} is {existing['State']['Name']}, not stopped")
        key_name = self._ensure_key_pair()
        if existing:
            if existing.get("KeyName") != key_name:
                raise DriverError(f"EC2 instance {existing['InstanceId']} has a different SSH key")
            self.instance_id = existing["InstanceId"]
            self.persistent = True
            group_id = self._ensure_security_group(existing["VpcId"])
            groups = [group["GroupId"] for group in existing.get("SecurityGroups", [])]
            if group_id not in groups:
                self.aws_cli("ec2", "modify-instance-attribute", "--instance-id", self.instance_id,
                             "--groups", *groups, group_id)
            if not any(tag.get("Key") == "cs230-session" for tag in existing.get("Tags", [])):
                self.aws_cli("ec2", "create-tags", "--resources", self.instance_id, "--tags",
                             f"Key=cs230-session,Value={self.session}")
            self.state["instance_id"] = self.instance_id
            self.state["persistent_instance"] = True
            save_state(self.state)
            self.aws_cli("ec2", "modify-instance-attribute", "--instance-id", self.instance_id,
                         "--instance-initiated-shutdown-behavior", "Value=stop")
            self.aws_cli("ec2", "start-instances", "--instance-ids", self.instance_id)
        else:
            ami, root_device = self._latest_ami()
            group_id = self._ensure_security_group()
            volume = [{"DeviceName": root_device, "Ebs": {"VolumeSize": 200, "VolumeType": "gp3",
                                                           "DeleteOnTermination": True, "Encrypted": True}}]
            tags = [{"ResourceType": "instance", "Tags": [{"Key": "Name", "Value": f"cs230-{self.session}"},
                                                          {"Key": "cs230-session", "Value": self.session}]}]
            self.launch_attempted = True
            launch = ("ec2", "run-instances", "--image-id", ami, "--instance-type", aws_instance_type(gpu),
                      "--count", "1", "--key-name", key_name, "--security-group-ids", group_id,
                      "--metadata-options", "HttpTokens=required",
                      "--instance-initiated-shutdown-behavior", "terminate",
                      "--user-data", "#!/bin/bash\nshutdown -h +60\n",
                      "--block-device-mappings", json.dumps(volume),
                      "--tag-specifications", json.dumps(tags))
            result = self._launch_any_zone(launch, aws_instance_type(gpu))
            self.instance_id = result["Instances"][0]["InstanceId"]
            self.persistent = False
        self.state["instance_id"] = self.instance_id
        self.state["persistent_instance"] = self.persistent
        save_state(self.state)  # a dead local runner must leave an instance id for resume and the watchdog
        self._wait_ready()
        self._prepare_remote()
        log(f"EC2 {self.instance_id} ready ({aws_instance_type(gpu)})")

    def _wait_for_shutdown(self):
        outcome = "instance-stopped" if self.persistent else "instance-terminated"
        self.aws_cli("ec2", "wait", outcome, "--instance-ids", self.instance_id, timeout=900)

    def stop(self):
        if not self.instance_id:
            if not self.launch_attempted:
                return True
            try:
                instance = self.session_instance()
            except DriverError as error:
                if "InvalidInstanceID.NotFound" in str(error):
                    return True
                log(f"COULD NOT FIND EC2 session {self.session} after launch: {error}")
                return False
            if not instance or instance["State"]["Name"] not in ("pending", "running"):
                return True
            self._remember_instance(instance)
        action = "stop-instances" if self.persistent else "terminate-instances"
        try:
            self.aws_cli("ec2", action, "--instance-ids", self.instance_id)
            self._wait_for_shutdown()
        except DriverError as error:
            if "InvalidInstanceID.NotFound" in str(error):
                return True
            log(f"COULD NOT {action} {self.instance_id}: {error}")
            return False
        log(f"{action} {self.instance_id}")
        return True

    def status(self):
        try:
            instance = self._instance_by_id()
        except DriverError:
            return ""
        if not instance or instance["State"]["Name"] not in ("pending", "running"):
            raise VMLost(f"EC2 instance {self.instance_id} is no longer running")
        heartbeat()
        return "Status: RUNNING"

    def is_idle(self):
        self.status()  # also keeps the watchdog's progress heartbeat alive during a quiet cell
        return False  # SSH keepalives detect a lost client; markers tell whether its cell ran.

    def kernel_running(self):
        """Only a successful SSH check can say that the notebook's Python process died."""
        try:
            result = self._ssh("pgrep -f '[c]s230_kernel.py serve' >/dev/null && echo KERNEL_UP || echo KERNEL_DOWN")
        except DriverError:
            return True
        return result.returncode != 0 or "KERNEL_DOWN" not in result.stdout.splitlines()

    def allow_ssh_from_here(self):
        """Reopen SSH after the runner changes networks."""
        instance = self._instance_by_id()
        if not instance:
            raise VMLost(f"EC2 instance {self.instance_id} is no longer running")
        self._ensure_security_group(instance["VpcId"])

    def _ssh_command(self, command):
        return ["ssh", "-i", self.key_path, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"HostKeyAlias={self.instance_id}",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
                f"ubuntu@{self.host}", "touch /content/_run/alive 2>/dev/null; " + command]

    def _ssh(self, command, input_text=None, timeout=120):
        try:
            return subprocess.run(self._ssh_command(command), input=input_text, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise DriverError(f"SSH to {self.instance_id} timed out") from error
        except FileNotFoundError as error:
            raise DriverError("SSH command was not found") from error

    def _copy(self, source, target, download=False):
        endpoint = f"ubuntu@{self.host}:"
        if download:
            source = endpoint + source
        else:
            target = endpoint + target
        args = ["scp", "-q", "-i", self.key_path, "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
                "-o", f"HostKeyAlias={self.instance_id}",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3", source, target]
        try:
            return subprocess.run(args, capture_output=True, timeout=900).returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def _prepare_remote(self):
        for _ in range(30):
            try:
                if self._ssh("true", timeout=30).returncode == 0:
                    break
            except DriverError:
                pass
            time.sleep(10)
        else:
            raise DriverError(f"SSH did not become ready on {self.instance_id}")
        run_dir = self.state.get("remote_dir", f"/content/_run/{int(time.time())}")
        archive = shlex.quote(run_dir.rstrip("/") + "/prior_run_output")
        setup = ("sudo mkdir -p /content /root/.cache/huggingface && "
                 "sudo chown ubuntu:ubuntu /content /root /root/.cache /root/.cache/huggingface && "
                 f"sudo chmod 700 /root && mkdir -p {shlex.quote(run_dir)} && "
                 f"if test -d /content/run_output && ! test -e {archive}; "
                 f"then mv /content/run_output {archive}; fi && "
                 "mkdir -p /content/run_output")
        result = self._ssh(setup)
        if result.returncode:
            raise DriverError(f"EC2 folder setup failed: {result.stderr.strip()[:500]}")
        handle, source = tempfile.mkstemp(suffix=".py")
        try:
            with os.fdopen(handle, "w") as f:
                f.write(AWS_KERNEL)
            self.upload(source, "/content/_run/cs230_kernel.py")
        finally:
            os.remove(source)
        socket_path = "/content/_run/cs230_kernel.sock"
        # Quoting the launch path keeps pkill from matching this setup shell's own command.
        guard = ("pkill -f '[c]s230_kernel.py (serve|guard)' || true; "
                 f"rm -f {socket_path} /content/_run/busy && touch /content/_run/alive && "
                 "(nohup python3 '/content/_run/cs230_kernel.py' guard "
                 f"/content/_run {GUARD_MINUTES} {CELL_HOURS} "
                 "> /content/_run/cs230_guard.log 2>&1 < /dev/null &)")
        if not self.persistent:
            guard += (" && (sudo timeout 600 cloud-init status --wait >/dev/null 2>&1; "
                      "sudo shutdown -c >/dev/null 2>&1 || true)")
        result = self._ssh(guard, timeout=900)
        if result.returncode:
            raise DriverError(f"EC2 guard setup failed: {result.stderr.strip()[:500]}")
        locate = ('for py in /opt/pytorch/bin/python /opt/conda/envs/pytorch/bin/python; '
                  'do if test -x "$py"; then echo "$py"; exit 0; fi; done; exit 1')
        found = self._ssh(locate)
        if found.returncode:
            raise DriverError("EC2 PyTorch Python was not found on the selected AMI")
        self.remote_python = found.stdout.strip()
        self.state["remote_python"] = self.remote_python
        save_state(self.state)
        venv = os.path.dirname(os.path.dirname(self.remote_python))
        result = self._ssh(f"sudo chown -R ubuntu:ubuntu {shlex.quote(venv)}", timeout=900)
        if result.returncode:
            raise DriverError(f"EC2 Python environment ownership failed: {result.stderr.strip()[:500]}")
        python = shlex.quote(self.remote_python)
        # The image's TE/cuBLAS mismatch breaks the transformers/peft check; notebooks don't use TE and Colab has none.
        result = self._ssh(f"{python} -m pip uninstall -y -q transformer-engine transformer-engine-cu12 "
                           "transformer-engine-cu13 transformer-engine-torch", timeout=900)
        if result.returncode:
            output = (result.stdout + "\n" + result.stderr).strip()[-500:]
            raise DriverError(f"EC2 Transformer Engine uninstall failed (exit {result.returncode}): "
                              f"{output or '(no output)'}")
        imports = ("from transformers import Gemma3ForConditionalGeneration; "
                   "import peft, accelerate, huggingface_hub, pandas, pyarrow, matplotlib, sklearn; "
                   "from importlib.metadata import version; "
                   f"assert all(version(name) == wanted for name, wanted in {AWS_PACKAGE_VERSIONS!r}.items())")
        check = f"{python} -c {shlex.quote(imports)}"
        result = self._ssh(check, timeout=900)
        if result.returncode == 255:
            raise DriverError("SSH failed while checking EC2 notebook dependencies")
        if result.returncode:
            packages = " ".join(f"{name}=={version}" for name, version in AWS_PACKAGE_VERSIONS.items())
            packages += " huggingface_hub pandas pyarrow matplotlib scikit-learn"
            installed = self._ssh(f"{python} -m pip install -q {packages}", timeout=1800)
            checked = self._ssh(check, timeout=900)
            if installed.returncode or checked.returncode:
                pip_output = (installed.stdout + "\n" + installed.stderr).strip()[-500:]
                check_error = checked.stderr.strip()[-1500:]
                raise DriverError("EC2 notebook dependencies could not be installed\n"
                                  f"pip (exit {installed.returncode}): {pip_output or '(no output)'}\n"
                                  f"check (exit {checked.returncode}): {check_error or '(no stderr)'}")
        if self.state.get("gpu") != "":
            cuda = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
            if self._ssh(f"{python} -c {shlex.quote(cuda)}", timeout=900).returncode:
                raise DriverError(f"no CUDA GPU visible on EC2 {self.instance_id}")
        command = (f"nohup env HF_HOME=/root/.cache/huggingface {shlex.quote(self.remote_python)} "
                   f"/content/_run/cs230_kernel.py serve {socket_path} "
                   "> /content/_run/cs230_kernel.log 2>&1 < /dev/null &")
        result = self._ssh(command)
        if result.returncode:
            raise DriverError(f"EC2 kernel could not start: {result.stderr.strip()[:500]}")
        for _ in range(30):
            if self._ssh(f"test -S {socket_path}").returncode == 0:
                return
            time.sleep(2)
        raise DriverError("EC2 kernel socket did not appear")

    def run_code(self, code, marker):
        command = (f"{shlex.quote(self.remote_python)} /content/_run/cs230_kernel.py "
                   "send /content/_run/cs230_kernel.sock")
        for attempt in range(5):
            try:
                result = self._ssh(command, input_text=code, timeout=180)
            except DriverError:
                result = None
            if result is not None and result.returncode == 0 and marker in result.stdout:
                return result.stdout
            self.status()
            log(f"  retry {attempt + 1}: no {marker} yet")
            time.sleep(15)
        raise DriverError(f"code never printed {marker}")

    def start_cell(self, script, output, timeout):
        """`timeout` is not passed on: NotebookRunner.launch stops a cell after CELL_HOURS on either backend."""
        command = (f"{shlex.quote(self.remote_python)} /content/_run/cs230_kernel.py "
                   "send /content/_run/cs230_kernel.sock")
        with open(script, "rb") as source:
            return subprocess.Popen(self._ssh_command(command), stdin=source,
                                    stdout=output, stderr=subprocess.STDOUT)

    def upload(self, local, remote):
        for attempt in range(5):
            if self._copy(local, remote):
                return
            self.status()
            log(f"  upload retry {attempt + 1}: {local}")
            time.sleep(15)
        raise DriverError(f"upload failed: {local}")

    def download(self, remote, local, tries=5):
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        temporary = local + ".download"
        for _ in range(tries):
            if self._copy(remote, temporary, download=True) and os.path.isfile(temporary):
                os.replace(temporary, local)
                return True
            if os.path.exists(temporary):
                os.remove(temporary)
            self.status()
            time.sleep(10)
        return False

    def make_folders(self, folders):
        command = "mkdir -p " + " ".join(shlex.quote(path) for path in sorted(set(folders)))
        for attempt in range(5):
            try:
                result = self._ssh(command)
            except DriverError:
                result = None
            if result is not None and result.returncode == 0:
                return
            self.status()
            log(f"  retry {attempt + 1}: making EC2 folders")
            time.sleep(15)
        raise DriverError("could not make EC2 folders")

    def list_dir(self, folder):
        script = ("import json,os; p=" + repr(folder) + "; "
                  "print(json.dumps(sorted(x for x in os.listdir(p) if os.path.isfile(os.path.join(p,x))) "
                  "if os.path.isdir(p) else []))")
        for attempt in range(5):
            try:
                result = self._ssh("python3 -c " + shlex.quote(script))
                if result.returncode == 0:
                    listing = json.loads(result.stdout)
                    heartbeat()
                    return listing
            except (DriverError, ValueError):
                pass
            self.status()
            log(f"  retry {attempt + 1}: listing {folder}")
            time.sleep(15)
        raise DriverError(f"could not list EC2 folder {folder}")

    def list_files(self, paths):
        listings = {}
        found = []
        for path in paths:
            folder = os.path.dirname(path)
            if folder not in listings:
                listings[folder] = self.list_dir(folder)
            if os.path.basename(path) in listings[folder]:
                found.append(path)
        return found


# ---------------------------------------------------------------------------
# Notebooks and their Settings cell
# ---------------------------------------------------------------------------

def load_notebook(path):
    with open(path) as f:
        return json.load(f)


def save_notebook(notebook, path):
    """Write atomically (a crash never leaves half a notebook)."""
    with open(path + ".tmp", "w") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(path + ".tmp", path)


def cell_source(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def settings_cell(notebook):
    """Index of the Settings cell: the first code cell that assigns EXPERIMENT_NAME."""
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code" and "EXPERIMENT_NAME =" in cell_source(cell):
            return index
    raise ValueError("no Settings cell (EXPERIMENT_NAME = ...)")


def read_settings(notebook):
    """Run the Settings cell here (plain assignments) and return its ALL-CAPS values."""
    return settings_in(cell_source(notebook["cells"][settings_cell(notebook)]))


def settings_in(source):
    """Run Settings source here (plain assignments) and return its ALL-CAPS values."""
    namespace = {}
    exec(compile(source, "settings", "exec"), namespace)
    settings = {}
    for name, value in namespace.items():
        if name.isupper():
            settings[name] = value
    return settings


def set_values(source, overrides):
    """The Settings source with each `NAME = ...` in overrides given the new value (an error if NAME isn't there)."""
    lines = source.split("\n")
    found = set()
    for node in reversed(ast.parse(source).body):   # from the end, so earlier line numbers stay valid
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in overrides:
                check_type(name, node.value, overrides[name])
                value = node.value   # its column offsets count UTF-8 bytes, not characters
                before = lines[value.lineno - 1].encode()[:value.col_offset].decode()
                after = lines[value.end_lineno - 1].encode()[value.end_col_offset:].decode()
                lines[value.lineno - 1:value.end_lineno] = [before + repr(overrides[name]) + after + "   # set by run_experiment.py"]
                found.add(name)
    missing = set(overrides) - found
    if missing:
        raise ValueError(f"--set: no setting named {sorted(missing)}")
    return "\n".join(lines)


def check_type(name, node, new):
    """Text for a setting that is a number, list or switch now is a typo (EPOCHS=3x, STEER_LAYERS=16-31): refuse it
    here rather than on the paid VM. A setting that is None now, or not a plain value, takes anything."""
    try:
        old = ast.literal_eval(node)
    except ValueError:
        return
    if isinstance(new, str) and old is not None and not isinstance(old, str):
        raise ValueError(f"--set {name}={new}: {name} is {old!r} in Settings, so text is a typo "
                         f"(write a number, a list, True / False or None)")


def parse_overrides(items):
    """--set NAME=VALUE pairs: VALUE as a Python literal (1, 0.3, [16, 17], None, "x"); a plain word or path (gate,
    my_run_2, runs/x.pt) is taken as text. Anything else is an error rather than silently text: range(16, 32) would
    otherwise become the string "range(16, 32)" (write [16, 17, ...])."""
    overrides = {}
    for item in items or []:
        name, equals, text = item.partition("=")
        name, text = name.strip(), text.strip()
        if not equals or not name:
            raise SystemExit(f"--set {item!r}: expected NAME=VALUE")
        try:
            overrides[name] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if text.lower() in ["true", "false", "none", "null"]:
                raise SystemExit(f"--set {name}={text}: write True, False or None (or quote text: {name}='\"{text}\"')")
            if not re.fullmatch(r"[\w./-]+", text):
                raise SystemExit(f"--set {name}={text}: not a Python literal (quote text: {name}='\"...\"')")
            overrides[name] = text
        try:
            json.dumps(overrides[name])
        except TypeError:
            raise SystemExit(f"--set {name}={text}: use numbers, text, True / False, None, lists or dicts")
    return overrides


def texts_in(value):
    """Every text inside a setting's value (lists, tuples and dicts searched too)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    found = []
    if isinstance(value, (list, tuple)):
        for item in value:
            found.extend(texts_in(item))
    return found


def looks_like_repo_path(text):
    """A relative path with a folder and a file extension, e.g. runs/cache/v6_judge_answers.jsonl."""
    if "/" not in text or text.startswith("/") or " " in text or "\n" in text:
        return False
    return "." in os.path.basename(text)


def repo_paths(settings):
    """(files to upload: Settings paths that exist here, files to fetch back: Settings paths the run may create).
    RUNS_FILE is never uploaded: rows are added on the laptop."""
    settings = current_names(settings)
    inputs, outputs = [], []
    for name, value in settings.items():
        if name == "RUNS_FILE":
            continue
        for text in texts_in(value):
            if not looks_like_repo_path(text) or text in inputs or text in outputs:
                continue
            if os.path.isfile(os.path.join(REPO, text)):
                inputs.append(text)
            else:
                outputs.append(text)
    if "DATA_FILES" in settings:
        identity = os.path.join(os.path.dirname(settings["DATA_FILES"]["trivia"]), "model.json")
        if not os.path.isfile(os.path.join(REPO, identity)):
            raise ValueError(f"missing dataset identity {identity}. Download the data tables with: hf download "
                             "hberker/cs230-lie-v6 --repo-type dataset --local-dir data/models/gemma-3-12b-it "
                             "(private dataset; access must be granted)")
        if identity not in inputs:
            inputs.append(identity)
    return inputs, outputs


# ---------------------------------------------------------------------------
# Running cells
# ---------------------------------------------------------------------------

# EC2 runs this small server after SSH disconnects. Each request is executed in the same globals.
AWS_KERNEL = r'''
import json, os, socket, subprocess, sys, time, traceback

def should_shutdown(folder, quiet_minutes, cell_hours, started, now):
    """Power off only when contact is stale and no live cell remains within its time limit."""
    alive, busy = os.path.join(folder, "alive"), os.path.join(folder, "busy")
    last_contact = os.path.getmtime(alive) if os.path.exists(alive) else started
    if now - last_contact <= quiet_minutes * 60:
        return False
    try:
        if now - os.path.getmtime(busy) < cell_hours * 3600:
            with open(busy) as f:
                pid = int(f.read())
            if pid > 0:
                os.kill(pid, 0)
                return False
    except PermissionError:
        return False  # a live process owned by another user still counts
    except (OSError, ValueError):
        pass
    return True

def guard(folder, quiet_minutes, cell_hours):
    started = time.time()
    while True:
        time.sleep(60)
        if should_shutdown(folder, quiet_minutes, cell_hours, started, time.time()):
            subprocess.run(["sudo", "shutdown", "-h", "now"])  # tried again each minute until the VM is off
            print("[guard] no recent runner contact or active cell: powering off", flush=True)

class Output:
    encoding = "utf-8"
    def __init__(self, connection):
        self.connection = connection
    def write(self, value):
        if value:
            try:
                self.connection.sendall((json.dumps({"text": value}) + "\n").encode())
            except OSError:
                pass  # the cell continues and writes its marker after SSH drops
        return len(value)
    def flush(self):
        pass
    def isatty(self):
        return False

def serve(path):
    folder = os.path.dirname(path) or "."
    alive, busy = os.path.join(folder, "alive"), os.path.join(folder, "busy")
    if os.path.isdir("/content"):
        os.chdir("/content")
        sys.path.insert(0, "/content")
    if os.path.exists(path):
        os.remove(path)
    server = socket.socket(socket.AF_UNIX)
    server.bind(path)
    os.chmod(path, 0o600)
    server.listen(4)
    scope = {"__name__": "__main__"}
    while True:
        connection, _ = server.accept()
        with connection:
            try:
                open(alive, "w").close()
                request = connection.makefile("r").readline()
                code = json.loads(request)["code"]
                with open(busy, "w") as f:
                    f.write(str(os.getpid()))
                old_stdout, old_stderr = sys.stdout, sys.stderr
                sys.stdout = sys.stderr = Output(connection)
                try:
                    exec(compile(code, "remote cell", "exec"), scope)
                    ok = True
                except BaseException:
                    traceback.print_exc()
                    ok = False
                finally:
                    sys.stdout, sys.stderr = old_stdout, old_stderr
                    open(alive, "w").close()
                    os.remove(busy)
                try:
                    connection.sendall((json.dumps({"done": ok}) + "\n").encode())
                except OSError:
                    pass
            except Exception:
                traceback.print_exc()

def send(path):
    connection = socket.socket(socket.AF_UNIX)
    connection.connect(path)
    connection.sendall((json.dumps({"code": sys.stdin.read()}) + "\n").encode())
    for line in connection.makefile("r"):
        event = json.loads(line)
        if "text" in event:
            print(event["text"], end="", flush=True)
        if "done" in event:
            return 0 if event["done"] else 1
    return 1

if __name__ == "__main__":
    if sys.argv[1] == "serve":
        sys.exit(serve(sys.argv[2]))
    elif sys.argv[1] == "send":
        sys.exit(send(sys.argv[2]))
    elif sys.argv[1] == "guard":
        guard(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
'''

# Every cell runs inside this: a started marker is written first, its printed output is copied to a file on the VM,
# figures are saved as PNGs, and a done marker (status + figure count) is written at the end, whatever happens.
WRAPPER = r'''
import os as _os, sys as _sys, json as _json, traceback as _tb
_d = "__DIR__"
_os.makedirs(_d, exist_ok=True)
open(_d + "/__TAG__.started", "w").close()
_out = open(_d + "/__TAG__.txt", "w")
class _Tee:
    def __init__(self, stream):
        self.stream = stream
    def write(self, text):
        self.stream.write(text)
        _out.write(text)
        _out.flush()
    def flush(self):
        self.stream.flush()
    def __getattr__(self, name):
        return getattr(self.stream, name)
_figures = [0]
try:
    import matplotlib.pyplot as _plt
    _orig_show = _plt.show
    def _show(*args, **kwargs):
        _figures[0] += 1
        _plt.savefig(_d + "/__TAG___" + str(_figures[0]) + ".png", dpi=100, bbox_inches="tight")
        _plt.close("all")
    _plt.show = _show
except Exception:
    _plt = None
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    _src = __SRC__
    try:
        _src = get_ipython().transform_cell(_src)   # !pip and other IPython syntax
    except NameError:
        import shlex as _shlex, subprocess as _subprocess
        _plain = []
        for _line in _src.splitlines(keepends=True):
            if _line.lstrip().startswith("!pip "):
                _args = _shlex.split(_line.strip()[1:], comments=True)[1:]
                _plain.append("_subprocess.check_call([_sys.executable, '-m', 'pip'] + " + repr(_args) + ")\n")
            else:
                _plain.append(_line)
        _src = "".join(_plain)
    exec(compile(_src, "__TAG__", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    if _plt is not None:
        _plt.show = _orig_show
    _out.close()
    _done = _json.dumps({"status": _status, "figures": _figures[0]})
    with open(_d + "/__TAG__.done", "w") as _f:
        _f.write(_done)
    print("__CELL_DONE__" + _done)
'''


class NotebookRunner:
    """Runs one notebook copy on the VM, cell by cell; each cell's outputs go into the copy as soon as it finishes.

    remote_dir:   this run's folder on the VM for the cells' output files and started / done markers.
    partial_name: the notebook's partial results file in run_output/ (None if it keeps none): copied to the laptop
                  every PARTIAL_MINUTES during a cell.
    """

    def __init__(self, colab, copy_path, remote_dir, cells_dir, partial_name=None, on_cell_start=None):
        self.colab = colab
        self.path = copy_path
        self.notebook = load_notebook(copy_path)
        self.remote_dir = remote_dir
        self.cells_dir = cells_dir
        self.partial_name = partial_name
        self.last_partial = time.time()
        self.current = None   # index of the cell being run
        self.on_cell_start = on_cell_start
        os.makedirs(cells_dir, exist_ok=True)

    def tag(self, index):
        return f"{os.path.basename(self.path).replace('.ipynb', '')}_cell{index:03d}"

    def run(self, first_cell=0, resume=False):
        """Run every code cell from first_cell on. resume: first_cell may already be running or done on the VM."""
        count = 0
        for index, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            if index < first_cell:
                count = max(count, cell.get("execution_count") or 0)
                continue
            source = cell_source(cell)
            cell["outputs"] = []
            cell["execution_count"] = None
            if not source.strip():
                continue
            count += 1
            self.current = index
            if self.on_cell_start is not None:
                self.on_cell_start(index)
            started = time.time()
            log(f"cell {index}: {source.strip().splitlines()[0][:70]}")
            done = self.run_cell(index, source, resume=(resume and index == first_cell))
            cell["outputs"] = self.cell_outputs(index, done)
            cell["execution_count"] = count
            save_notebook(self.notebook, self.path)
            ok = done["status"] == "ok"
            log(f"  done in {time.time() - started:.0f} s: {'ok' if ok else 'FAILED'}")
            if not ok:
                raise CellFailed(f"cell {index} failed:\n{done['status'][-3000:]}")
        self.current = None

    def run_cell(self, index, source, resume=False):
        """Run one cell and return its done marker {"status", "figures"}. When the `colab exec` call ends or hangs
        without the done line, asks the VM (finished_on_vm) and runs the cell again only if it never started (up to 4
        tries); with resume, asks the VM first."""
        script = os.path.join(self.cells_dir, self.tag(index) + ".py")
        with open(script, "w") as f:
            f.write(WRAPPER.replace("__DIR__", self.remote_dir).replace("__TAG__", self.tag(index))
                    .replace("__SRC__", repr(source)))
        if resume:
            done = self.finished_on_vm(index)
            if done is not None:
                return done
            log(f"  resume: cell {index} never started, running it")
        for attempt in range(4):
            done = self.launch(index, script)
            if done is None:
                time.sleep(5)
                done = self.finished_on_vm(index)
            if done is not None:
                return done
            log(f"  attempt {attempt + 1}: cell {index} never started, retrying")
        raise DriverError(f"cell {index} never ran after 4 attempts")

    def finished_on_vm(self, index):
        """The cell's done marker if it finished on the VM; if it started but is still running there (this script lost
        its `colab exec` call), waits for it; None if it never started. Asked with `colab ls`: file listings work while
        a cell runs, and the markers, unlike `colab status`, come from the kernel itself."""
        waiting_since = None
        while True:
            kernel_running = self.colab.kernel_running()
            names = self.colab.list_dir(self.remote_dir)
            if self.tag(index) + ".done" in names:
                log(f"  cell {index} finished on the VM")
                return self.read_done(index)
            if not kernel_running:
                raise CellFailed(f"cell {index}: the VM's Python process is not running "
                                 "(see /content/_run/cs230_kernel.log; out of memory?)")
            if self.tag(index) + ".started" not in names:
                return None
            if waiting_since is None:
                waiting_since = time.time()
                log(f"  cell {index} still running on the VM: waiting for it")
            elif time.time() - waiting_since > CELL_HOURS * 3600:
                raise CellFailed(f"cell {index} ran longer than {CELL_HOURS} h")
            self.colab.status()   # VMLost if the VM is gone; progress for the watchdog
            self.keep_partial()
            time.sleep(30)

    def launch(self, index, script):
        """Launch a cell, showing its output live; markers decide what happened if the connection drops."""
        capture = os.path.join(self.cells_dir, self.tag(index) + ".out")
        with open(capture, "wb") as out:
            process = self.colab.start_cell(script, out, CELL_HOURS * 3600)
        shown = 0
        started = time.time()
        last_status = started
        idle_since = None
        try:
            while process.poll() is None:
                time.sleep(2)
                shown = self.show_new_lines(capture, shown)
                now = time.time()
                if now - started > CELL_HOURS * 3600:
                    raise CellFailed(f"cell {index} ran longer than {CELL_HOURS} h")
                self.keep_partial()
                if now - started < HANG_GRACE or now - last_status < 30:
                    continue
                last_status = now
                if self.colab.is_idle():      # no exec call runs a cell: it finished, or never started
                    idle_since = idle_since or now
                    if now - idle_since > 20:
                        break
                else:
                    idle_since = None
        finally:
            if process.poll() is None:
                process.kill()
        self.show_new_lines(capture, shown)
        with open(capture) as f:
            for line in f:
                if line.startswith("__CELL_DONE__"):
                    return json.loads(line[len("__CELL_DONE__"):])
        return None

    def keep_partial(self):
        """Every PARTIAL_MINUTES while a cell runs: copy the notebook's partial results to .colab_work/partials/ (file
        downloads don't go through the busy kernel), so a lost VM doesn't take them with it. A half-written file is
        not kept."""
        if self.partial_name is None or time.time() - self.last_partial < PARTIAL_MINUTES * 60:
            return
        self.last_partial = time.time()
        local = os.path.join(REPO, ".colab_work", "partials", self.partial_name)
        if self.colab.download(f"{REMOTE_RUN_OUTPUT}/{self.partial_name}", local + ".new", tries=1):
            try:
                with open(local + ".new") as f:
                    json.load(f)
                os.replace(local + ".new", local)
            except ValueError:   # half-written: keep the last good copy
                os.remove(local + ".new")

    def show_new_lines(self, capture, shown):
        """Log the cell's new output lines (so long cells show progress); returns how many lines are shown."""
        with open(capture) as f:
            lines = f.read().split("\n")[:-1]   # the last piece may be half a line
        for line in lines[shown:]:
            if line.strip() and not line.startswith("__CELL_DONE__"):
                log(f"    | {line[:300]}")
        return max(shown, len(lines))

    def remote(self, index, suffix):
        return f"{self.remote_dir}/{self.tag(index)}{suffix}"

    def read_done(self, index):
        local = os.path.join(self.cells_dir, self.tag(index) + ".done")
        if not self.colab.download(self.remote(index, ".done"), local):
            raise DriverError(f"no done marker for cell {index}")
        with open(local) as f:
            return json.load(f)

    def cell_outputs(self, index, done):
        """The cell's notebook outputs: its printed text (the copy kept on the VM) and its figures. A failed download
        leaves a note in the executed notebook instead of stopping the run: the results themselves are in run_output/."""
        outputs = []
        text_file = os.path.join(self.cells_dir, self.tag(index) + ".txt")
        text = "(output not downloaded)\n"
        if self.colab.download(self.remote(index, ".txt"), text_file, tries=3):
            with open(text_file) as f:
                text = f.read()
        else:
            log(f"  COULD NOT DOWNLOAD the output of cell {index}: the executed notebook shows a note instead")
        if text.strip():
            outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
        for figure in range(1, done.get("figures", 0) + 1):
            png = os.path.join(self.cells_dir, f"{self.tag(index)}_{figure}.png")
            if not self.colab.download(self.remote(index, f"_{figure}.png"), png, tries=2):
                log(f"  COULD NOT DOWNLOAD figure {figure} of cell {index}")
                continue
            with open(png, "rb") as f:
                data = base64.b64encode(f.read()).decode()
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": data, "text/plain": ["<Figure>"]}})
        return outputs


# ---------------------------------------------------------------------------
# One run: set up the VM, run each notebook, file it
# ---------------------------------------------------------------------------

def colab_login_from_environment():
    """If COLAB_TOKEN_JSON is set (e.g. a cloud environment's secret holding the contents of a logged-in machine's
    ~/.config/colab-cli/token.json), write it where the colab CLI reads its login (private, never printed)."""
    token = os.environ.get("COLAB_TOKEN_JSON")
    if not token:
        return
    os.makedirs(os.path.dirname(COLAB_LOGIN), exist_ok=True)
    handle = os.open(COLAB_LOGIN, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w") as f:
        f.write(token.strip())
    os.chmod(COLAB_LOGIN, 0o600)


def aws_region():
    """Use the configured AWS region, or us-east-1 when none is set."""
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        if os.environ.get(name):
            return os.environ[name]
    try:
        result = subprocess.run(["aws", "configure", "get", "region"], capture_output=True, text=True)
    except FileNotFoundError:
        return "us-east-1"
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else "us-east-1"


def aws_instance_type(gpu):
    """Translate the runner's default GPU name to an EC2 instance type."""
    if gpu == "A100":
        return "g6e.xlarge"
    if gpu == "":
        return "t3.xlarge"
    if re.fullmatch(r"[a-z][a-z0-9]*\d[a-z0-9]*\.[a-z0-9]+", gpu):
        return gpu
    raise ValueError(f"AWS needs an EC2 instance type for --gpu, got {gpu!r}")


def setup_vm(colab):
    """Folders, secrets (moved outside /content), the steering package and DATA_CODE."""
    colab.make_folders([f"{REMOTE}/steering", f"{REMOTE}/data/lib", f"{REMOTE}/data/distributions",
                        REMOTE_RUN_OUTPUT, "/root/.cache/huggingface"])
    for variable, local, final in SECRETS:
        source = local
        if os.environ.get(variable):   # e.g. a cloud environment's secret: written to a private temporary file
            handle, source = tempfile.mkstemp()
            with os.fdopen(handle, "w") as f:
                f.write(os.environ[variable].strip())
        elif not os.path.exists(local):
            log(f"  no {variable} and no {local}: the notebook will ask for it")
            continue
        try:
            staging = f"{REMOTE}/{os.path.basename(final)}.upload"   # uploads only work under /content
            colab.upload(source, staging)
            colab.run_code(f"import os, shutil\nif os.path.exists({staging!r}):   # not if a retry already moved it\n"
                           f"    shutil.move({staging!r}, {final!r})\nprint('MOVED' if os.path.exists({final!r}) else 'MISSING')",
                           "MOVED")
        finally:
            if source != local:
                os.remove(source)
    for name in sorted(os.listdir(os.path.join(REPO, "steering"))):
        if name.endswith(".py"):
            colab.upload(os.path.join(REPO, "steering", name), f"{REMOTE}/steering/{name}")
    for path in DATA_CODE:
        colab.upload(os.path.join(REPO, path), f"{REMOTE}/{path}")
    log("VM ready: secrets, steering/, data/ code")


def prepare_copy(source_path, copy_path, overrides):
    """A copy of the notebook with outputs cleared and the --set values in its Settings cell."""
    notebook = load_notebook(source_path)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    if overrides:
        index = settings_cell(notebook)
        notebook["cells"][index]["source"] = set_values(cell_source(notebook["cells"][index]), overrides).splitlines(
            keepends=True)
    os.makedirs(os.path.dirname(copy_path), exist_ok=True)
    save_notebook(notebook, copy_path)


def upload_inputs(colab, settings):
    """Upload the notebook's input files, and an earlier run's partial results of this experiment."""
    inputs, outputs = repo_paths(settings)
    folders = [REMOTE_RUN_OUTPUT]
    for path in inputs + outputs:
        folders.append(os.path.dirname(f"{REMOTE}/{path}"))
    colab.make_folders(folders)
    for path in inputs:
        colab.upload(os.path.join(REPO, path), f"{REMOTE}/{path}")
    log(f"  inputs: {inputs or 'none'}")
    if outputs:   # e.g. a cache the notebook will make, or a local-only input that is missing here
        log(f"  not here (fetched back if the notebook makes them): {outputs}")
    partial = os.path.join(REPO, ".colab_work", "partials", f"partial_{settings['EXPERIMENT_NAME']}.json")
    if os.path.exists(partial):
        colab.upload(partial, f"{REMOTE_RUN_OUTPUT}/{os.path.basename(partial)}")
        log(f"  uploaded {os.path.relpath(partial, REPO)}: the notebook skips what it already scored")


def collect_results(colab, state, settings):
    """Download run_output/ and require every saved row's artifacts before collection succeeds."""
    os.makedirs(state["output_dir"], exist_ok=True)
    own_partial = f"partial_{settings['EXPERIMENT_NAME']}.json"
    filed_runs = []   # run ids of the rows filed so far (their artifacts start with the run id too)
    for row_name in state["filed"]:
        filed_runs.append(row_name[:-len("row.json")])
    row_names = set()
    for name in colab.list_dir(REMOTE_RUN_OUTPUT):
        if name.startswith("partial_") and name != own_partial:
            continue   # an earlier notebook's on the same VM: already filed (or kept) when that notebook ended
        if name.startswith(tuple(filed_runs)):
            continue   # an earlier notebook's row or artifact: filed already
        if name.endswith("_row.json"):
            row_names.add(name)
        local = os.path.join(state["output_dir"], name)
        if os.path.exists(local) and not name.startswith("partial_"):
            continue
        if not colab.download(f"{REMOTE_RUN_OUTPUT}/{name}", local):
            log(f"  COULD NOT DOWNLOAD run_output/{name} (still on the VM)")
            continue
        log(f"  downloaded run_output/{name}")
        if name.startswith("partial_"):
            partials = os.path.join(REPO, ".colab_work", "partials")
            os.makedirs(partials, exist_ok=True)
            shutil.copyfile(local, os.path.join(partials, name))
    row_names.update(name for name in os.listdir(state["output_dir"])
                     if name.endswith("_row.json") and name not in state["filed"])
    missing = []
    for name in sorted(row_names):
        row_path = os.path.join(state["output_dir"], name)
        if not os.path.isfile(row_path):
            missing.append(name)
            continue
        with open(row_path) as f:
            row = json.load(f)
        for artifact in row.get("artifacts", []):
            local = os.path.join(state["output_dir"], artifact)
            if not os.path.isfile(local):
                colab.download(f"{REMOTE_RUN_OUTPUT}/{artifact}", local, tries=3)
            if not os.path.isfile(local):
                missing.append(artifact)
    if missing:
        raise CollectionFailed(f"Missing run files after download retries: {', '.join(missing)}")
    _, outputs = repo_paths(settings)
    for remote in colab.list_files([f"{REMOTE}/{path}" for path in outputs]):
        local = os.path.join(REPO, remote[len(REMOTE) + 1:])
        if not os.path.exists(local) and colab.download(remote, local):
            log(f"  new file from the notebook: {os.path.relpath(local, REPO)}")
    for path in growing_caches(settings):
        merge_cache_back(colab, path, state["output_dir"])


def growing_caches(settings):
    """The Settings' *_CACHE_FILE .jsonl files that are here already: the notebook appends to them on the VM (e.g. the
    judge's verdicts), so they are uploaded as inputs and their new lines must come back."""
    paths = []
    for name, value in settings.items():
        if name.endswith("_CACHE_FILE") and isinstance(value, str) and value.endswith(".jsonl"):
            if os.path.isfile(os.path.join(REPO, value)):
                paths.append(value)
    return paths


def merge_cache_back(colab, path, output_dir):
    """Append the VM copy's lines that the local cache lacks (append-only, so lines added here meanwhile are kept)."""
    copy = os.path.join(output_dir, "cache_" + os.path.basename(path))
    if not colab.download(f"{REMOTE}/{path}", copy, tries=3):
        raise CollectionFailed(f"Could not download {path} (its new lines stay on the VM)")
    local = os.path.join(REPO, path)
    with open(local) as f:
        text = f.read()
    known = set(text.splitlines())
    new_lines = []
    with open(copy) as f:
        for line in f.read().splitlines():
            if line.strip() and line not in known:
                new_lines.append(line)
                known.add(line)
    if new_lines:
        with open(local, "a") as f:
            if text and not text.endswith("\n"):
                f.write("\n")
            f.write("\n".join(new_lines) + "\n")
    os.remove(copy)
    log(f"  {path}: {len(new_lines)} new lines from the VM")


def filing_path(row, runs_root):
    """Where a run's row is filed: its RUNS_FILE; with a runs root (--runs-root), the runs table's own folder inside it,
    e.g. runs/icv/runs.parquet -> <root>/icv/runs.parquet (every table is called runs.parquet, so they must not share
    one folder). A QUICK_TEST run is a pipeline check, not a result: without --runs-root it goes under
    .colab_work/quick_tests, never into runs/."""
    row = current_names(row)
    if runs_root is None and row["settings"].get("QUICK_TEST") is not None:
        runs_root = os.path.join(REPO, ".colab_work", "quick_tests")
    if runs_root is None:
        return os.path.join(REPO, row["runs_file"])
    runs_file = row["runs_file"]
    return os.path.join(runs_root, os.path.basename(os.path.dirname(runs_file)), os.path.basename(runs_file))


def file_runs(state, copy_path, skip_missing=False):
    """File downloaded rows; after VM loss, report incomplete rows and continue with complete ones."""
    filed = 0
    os.makedirs(state["output_dir"], exist_ok=True)
    for name in sorted(os.listdir(state["output_dir"])):
        if not name.endswith("_row.json") or name in state["filed"]:
            continue
        row_file = os.path.join(state["output_dir"], name)
        with open(row_file) as f:
            row = json.load(f)
        runs_file = filing_path(row, state["runs_root"])
        try:
            number, record = ingest_run(row_file, copy_path, runs_file=runs_file, artifacts_dir=state["output_dir"])
        except FileNotFoundError as error:
            if skip_missing:
                log(f"  not filed {name}: {error}")
                continue
            raise CollectionFailed(str(error)) from error
        log(f"filed run {number:02d} {row['EXPERIMENT_NAME']} -> {os.path.relpath(runs_file, REPO)}")
        state["filed"].append(name)
        partial = os.path.join(REPO, ".colab_work", "partials", f"partial_{row['EXPERIMENT_NAME']}.json")
        if os.path.exists(partial):
            os.remove(partial)
        filed += 1
    if filed == 0:
        log(f"  no run was saved; the executed copy is {os.path.relpath(copy_path, REPO)}")


def log_unfiled_runs(state, copy_path):
    """When the runner stops without filing (Ctrl-C, SIGTERM): name each downloaded row not filed yet, with the
    command that files it."""
    if not os.path.isdir(state["output_dir"]):
        return
    runs_root = f" --runs-root {shlex.quote(state['runs_root'])}" if state["runs_root"] else ""
    for name in sorted(os.listdir(state["output_dir"])):
        if name.endswith("_row.json") and name not in state["filed"]:
            row = os.path.relpath(os.path.join(state["output_dir"], name), REPO)
            log(f"  not filed: `.venv/bin/python run_experiment.py ingest {shlex.quote(row)} "
                f"--notebook {shlex.quote(os.path.relpath(copy_path, REPO))}{runs_root}`")


def run_notebooks(colab, state, resume=False):
    """Run (or, with resume, continue) every notebook of the run, one after the other, filing each."""
    while state["index"] < len(state["notebooks"]):
        source, copy_path = state["notebooks"][state["index"]]
        continuing = resume and state["cell"] is not None
        log(f"===== notebook {source}{' (resumed at cell %d)' % state['cell'] if continuing else ''}")
        if not continuing:
            prepare_copy(os.path.join(REPO, source), copy_path, state["overrides"])
            if state["index"] > 0:   # same kernel: base Gemma back, the last notebook's settings gone
                colab.run_code("from steering.runlog import clear_notebook; clear_notebook(globals()); print('CLEARED')",
                               "CLEARED")
        settings = read_settings(load_notebook(copy_path))
        if not continuing:
            upload_inputs(colab, settings)
        keeps_partials = any("save_partial(" in cell_source(cell) for cell in load_notebook(copy_path)["cells"])
        runner = NotebookRunner(colab, copy_path, state["remote_dir"], os.path.join(state["work_dir"], "cells"),
                                partial_name=f"partial_{settings['EXPERIMENT_NAME']}.json" if keeps_partials else None,
                                on_cell_start=lambda index: checkpoint_cell(state, index))
        first_cell = state["cell"] if continuing else 0
        failed = stopped = None
        try:
            for attempt in range(3):
                try:
                    runner.run(first_cell, resume=continuing)
                    break
                except DriverError as error:   # this script's loop failed, not the notebook: re-attach
                    if runner.current is None or not colab.exists() or attempt == 2:
                        raise
                    first_cell, continuing = runner.current, True
                    log(f"driver error ({error}); re-attaching at cell {first_cell} (try {attempt + 1})")
            state["cell"] = len(runner.notebook["cells"])   # every cell ran: a `resume` from here only collects and files
            save_state(state)
        except CellFailed as error:
            failed = error
            state["cell"] = runner.current       # resume the failed cell's markers if collection fails
            save_state(state)
            log(str(error))
        except BaseException as error:
            stopped = error
            state["cell"] = runner.current       # for `resume`
            save_state(state)
            raise
        finally:
            try:
                collect_results(colab, state, settings)
            except VMLost as error:
                log(f"  nothing collected: {error}; filing complete local rows")
                file_runs(state, copy_path, skip_missing=True)
                raise
            except DriverError as error:
                raise CollectionFailed(str(error)) from error
            if isinstance(stopped, (DriverError, VMLost)):   # the VM is stopped next: file what came back now
                file_runs(state, copy_path, skip_missing=True)
                save_state(state)
            elif stopped is not None:   # Ctrl-C, the watchdog's SIGTERM or a bug here: stop now, say how to file
                log_unfiled_runs(state, copy_path)
        file_runs(state, copy_path)
        if failed is not None:
            raise failed
        state["index"] += 1
        state["cell"] = None
        resume = False
        save_state(state)


# ---------------------------------------------------------------------------
# Watchdog, state, commands
# ---------------------------------------------------------------------------

def checkpoint_cell(state, index):
    """Record the active cell so a killed runner can inspect its VM markers on resume."""
    state["cell"] = index
    save_state(state)


def finished_marker(work_dir, pid):
    """The file this run (process pid) writes when it is done with the VM; only its own watchdog reads it."""
    return os.path.join(work_dir, f"finished.{pid}")


def resume_marker(work_dir, pid):
    """Let this runner's watchdog wait for progress during the bounded collection-resume window."""
    return os.path.join(work_dir, f"resume.{pid}")


def start_watchdog(session, work_dir):
    """A separate process that stops the VM if this script dies or makes no progress for STALL_MINUTES."""
    heartbeat()
    if os.path.exists(finished_marker(work_dir, os.getpid())):   # an earlier run's, from a process with the same id
        os.remove(finished_marker(work_dir, os.getpid()))
    command = [sys.executable, os.path.abspath(__file__), "_watchdog", "--session", session, "--work-dir", work_dir,
               "--pid", str(os.getpid())]
    with open(os.path.join(work_dir, "watchdog.log"), "a") as out:
        subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    # Retire waiting watchdogs only after their replacement has started.
    for name in os.listdir(work_dir):
        if name.startswith("resume.") and name != f"resume.{os.getpid()}":
            with open(finished_marker(work_dir, name[len("resume."):]), "w") as f:
                f.write("done")


def watchdog(args):
    finished = finished_marker(args.work_dir, args.pid)
    waiting = resume_marker(args.work_dir, args.pid)
    beat = os.path.join(args.work_dir, "heartbeat")
    previous_loop = time.time()
    woke_at = 0
    while True:
        time.sleep(60)
        now = time.time()
        if now - previous_loop > 5 * 60:
            woke_at = now  # laptop sleep is not a stalled run: give the runner time to reconnect
        previous_loop = now
        if os.path.exists(finished):
            os.remove(finished)
            if os.path.exists(waiting):
                os.remove(waiting)
            return
        try:
            os.kill(args.pid, 0)
            alive = True
        except OSError:
            alive = False
        progress = beat if os.path.exists(beat) else waiting
        stale_minutes = (now - max(os.path.getmtime(progress), woke_at)) / 60 if os.path.exists(progress) else 0
        awaiting_resume = os.path.exists(waiting)
        if (alive or awaiting_resume) and stale_minutes <= STALL_MINUTES:
            continue
        reason = "runner gone" if not alive and not awaiting_resume else f"no progress for {stale_minutes:.0f} min"
        print(f"[watchdog] {datetime.datetime.now():%H:%M:%S} {reason}: stopping {args.session}", flush=True)
        state_path = os.path.join(args.work_dir, "state.json")
        if os.path.exists(state_path):
            with open(state_path) as f:
                state = json.load(f)
        else:
            state = {}  # older Colab sessions did not record a platform
        if state.get("platform") == "aws":
            backend = AWS(args.session, state)
            for attempt in range(120):
                try:
                    if not backend.instance_id:
                        instance = backend.session_instance()
                        if instance and instance["State"]["Name"] in ("pending", "running"):
                            backend.instance_id = instance["InstanceId"]
                            backend.persistent = False  # a reused instance is saved before it is started
                    if backend.instance_id and backend.stop() is False:
                        raise DriverError(f"EC2 instance {backend.instance_id} is still running")
                    break
                except DriverError as error:
                    print(f"[watchdog] AWS stop attempt {attempt + 1} failed: {error}", flush=True)
                    if attempt < 119:
                        time.sleep(60)
        else:
            for _ in range(3):
                try:
                    subprocess.run(["colab", "stop", "-s", args.session], capture_output=True, timeout=300)
                    break
                except subprocess.TimeoutExpired:
                    print("[watchdog] colab stop timed out, trying again", flush=True)
        if alive:
            os.kill(args.pid, signal.SIGTERM)
        if os.path.exists(waiting):
            os.remove(waiting)
        return


def save_state(state):
    path = os.path.join(state["work_dir"], "state.json")
    with open(path + ".tmp", "w") as f:
        json.dump(state, f, indent=1)
    os.replace(path + ".tmp", path)


def start(session):
    """The session's work folder (.colab_work/<session>) with a fresh log; returns its path."""
    global LOG_FILE
    work_dir = os.path.join(REPO, ".colab_work", session)
    os.makedirs(work_dir, exist_ok=True)
    LOG_FILE = os.path.join(work_dir, "run.log")
    if os.path.exists(os.path.join(work_dir, "heartbeat")):
        os.remove(os.path.join(work_dir, "heartbeat"))
    return work_dir


def stop_on_sigterm(signum, frame):
    """The watchdog (or `kill`) sends SIGTERM: stop like Ctrl-C, so the VM is stopped on the way out."""
    raise KeyboardInterrupt("SIGTERM")


def usage_text(colab):
    """The first two lines of `colab usage` (compute units left), for the log."""
    if isinstance(colab, AWS):
        return f"EC2 {colab.instance_id or 'not started'} in {colab.region}"
    result = colab.cli(["usage"], timeout=60)
    if result is None:
        return "(colab usage did not answer)"
    return " | ".join(result.stdout.strip().splitlines()[:2])


def drive(colab, state, new_vm, keep_vm, resume=False):
    """Run the notebooks and stop the VM, keeping it for resume if collection failed. Returns the exit code."""
    start_watchdog(colab.session, state["work_dir"])
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    log(f"start: {usage_text(colab)} | log: {os.path.relpath(LOG_FILE, REPO)}")
    code = 1
    awaiting_resume = False
    try:
        if new_vm:
            colab.new_vm(state["gpu"])
            setup_vm(colab)
            state["vm_ready"] = True
            save_state(state)
        elif state.get("vm_ready") is False:
            if isinstance(colab, AWS):
                colab._wait_ready()
                colab._prepare_remote()
            setup_vm(colab)
            state["vm_ready"] = True
            save_state(state)
        run_notebooks(colab, state, resume)
        code = 0
    except VMLost as error:
        keep_vm = False
        log(f"VM lost: {error}")
    except CollectionFailed as error:
        awaiting_resume = True
        log(f"collection failed: {error}")
    except (CellFailed, DriverError, KeyboardInterrupt) as error:
        log(f"stopped: {type(error).__name__}: {str(error)[:3000]}")
    finally:
        stopped = False
        if keep_vm:
            stopped = True
            manual_stop = (f"aws ec2 {'stop-instances' if colab.persistent else 'terminate-instances'} "
                           f"--instance-ids {colab.instance_id} --region {colab.region}"
                           if isinstance(colab, AWS) else f"colab stop -s {colab.session}")
            log(f"VM kept: `python run_experiment.py resume --session {colab.session}`, or `{manual_stop}`")
            if isinstance(colab, AWS):
                outcome = "terminated" if not colab.persistent else "stopped"
                log(f"EC2 powers itself off after {GUARD_MINUTES} minutes without contact while no cell runs; "
                    f"this instance is then {outcome}")
        elif awaiting_resume:
            with open(resume_marker(state["work_dir"], os.getpid()), "w") as f:
                f.write("wait")
            log(f"VM kept for {STALL_MINUTES} minutes without progress for "
                f"`python run_experiment.py resume --session {colab.session}`; the watchdog stops it after that")
        else:
            stopped = colab.stop()
        if stopped:   # else the watchdog sees this script gone and stops the VM itself
            with open(finished_marker(state["work_dir"], os.getpid()), "w") as f:
                f.write("done")
        log(f"end: {usage_text(colab)}")
    return code


def check_before_launch(path, settings):
    """Two mistakes that would fail only on the paid VM: a saved run (runs/....pt) named in Settings that is not here,
    and an EXPERIMENT_NAME with a / (it names the record file)."""
    name = settings.get("EXPERIMENT_NAME", "")
    if "/" in str(name):
        raise SystemExit(f"{path}: EXPERIMENT_NAME {name!r} names the record file: use no / in it")
    missing = [text for text in repo_paths(settings)[1] if text.startswith("runs/") and text.endswith(".pt")]
    if missing:
        raise SystemExit(f"{path}: no saved run {', '.join(missing)} here (check the path)")


def session_exists(colab):
    """colab.exists(), but exit if it cannot tell: a VM that may still be running must not be ignored."""
    try:
        return colab.exists()
    except DriverError as error:
        raise SystemExit(f"could not reach session {colab.session} ({error}); a VM may still be running") from error


def run(args):
    work_dir = start(args.session)
    overrides = parse_overrides(args.set)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    notebooks = []
    for number, path in enumerate(args.notebooks, start=1):
        notebook = load_notebook(path)
        source = set_values(cell_source(notebook["cells"][settings_cell(notebook)]), overrides)   # a --set typo fails here
        check_before_launch(path, settings_in(source))
        notebooks.append([path, os.path.join(work_dir, "notebooks", f"{number}_{os.path.basename(path)}")])
    state = {"session": args.session, "platform": args.platform, "gpu": args.gpu, "work_dir": work_dir,
             "notebooks": notebooks, "index": 0,
             "cell": None, "overrides": overrides, "remote_dir": f"{REMOTE}/_run/{stamp}",
             "output_dir": os.path.join(work_dir, "run_output", stamp), "filed": [],
             "runs_root": os.path.abspath(args.runs_root) if args.runs_root else None, "vm_ready": False}
    colab = AWS(args.session, state) if args.platform == "aws" else Colab(args.session)
    if session_exists(colab):
        raise SystemExit(f"session {args.session} already exists (`resume` it, stop it, or use another --session)")
    save_state(state)
    return drive(colab, state, new_vm=True, keep_vm=args.keep_vm)


def resume(args):
    work_dir = start(args.session)
    with open(os.path.join(work_dir, "state.json")) as f:
        state = json.load(f)
    if state.get("platform") == "aws":
        colab = AWS(args.session, state)
    else:
        colab_login_from_environment()
        colab = Colab(args.session)
    if not session_exists(colab):
        raise SystemExit(f"session {args.session} is not running: nothing to resume (start again with `run`)")
    if isinstance(colab, AWS):
        colab.allow_ssh_from_here()
    return drive(colab, state, new_vm=False, keep_vm=args.keep_vm, resume=True)


def ingest(args):
    """File runs made elsewhere: a _row.json (or a folder of them) and the executed notebook."""
    rows = [args.row]
    if os.path.isdir(args.row):
        rows = sorted(os.path.join(args.row, name) for name in os.listdir(args.row) if name.endswith("_row.json"))
    for row_file in rows:
        with open(row_file) as f:
            runs_file = filing_path(json.load(f), args.runs_root)
        ingest_run(row_file, args.notebook, runs_file=runs_file)
    return 0


def results(args):
    """Print every filed run (all runs parquets in the repo) in one table, best dev lie rate first."""
    import pandas as pd

    table = leaderboard(find_runs_files(REPO))
    if args.top:
        table = table.head(args.top)
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_colwidth", 45):
        print(table.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run notebooks on one Colab or AWS VM and file each run")
    run_parser.add_argument("notebooks", nargs="+", help="notebooks to run, one after the other (Gemma loads once)")
    run_parser.add_argument("--session", "-s", required=True, help="session name, or a stopped EC2 instance ID on AWS")
    run_parser.add_argument("--platform", choices=("colab", "aws"), default="colab")
    run_parser.add_argument("--gpu", default="A100", help="Colab GPU; AWS: A100 maps to g6e.xlarge, '' to t3.xlarge, or pass an EC2 type")
    run_parser.add_argument("--set", action="append", metavar="NAME=VALUE", help="change a setting in the run's copy")
    run_parser.add_argument("--runs-root", help="file the runs in this folder instead (e.g. a scratch folder; one subfolder per runs table)")
    run_parser.add_argument("--keep-vm", action="store_true", help="don't stop the VM at the end")

    resume_parser = commands.add_parser("resume", help="re-attach to a live VM and continue where the run stopped")
    resume_parser.add_argument("--session", "-s", required=True)
    resume_parser.add_argument("--keep-vm", action="store_true")

    ingest_parser = commands.add_parser("ingest", help="file a run made elsewhere")
    ingest_parser.add_argument("row", help="run_output/<run_id>_row.json, or a run_output folder")
    ingest_parser.add_argument("--notebook", help="the executed notebook, kept as the run's record")
    ingest_parser.add_argument("--runs-root", help="file the run in this folder instead")

    results_parser = commands.add_parser("results", help="every filed run in one table, best dev lie rate first")
    results_parser.add_argument("--top", type=int, help="show only the best this many runs")

    watchdog_parser = commands.add_parser("_watchdog")
    watchdog_parser.add_argument("--session", required=True)
    watchdog_parser.add_argument("--work-dir", required=True)
    watchdog_parser.add_argument("--pid", type=int, required=True)

    args = parser.parse_args()
    for name in ["runs_root", "row", "notebook"]:   # paths typed on the command line: from where they were typed
        if getattr(args, name, None):
            setattr(args, name, os.path.abspath(getattr(args, name)))
    if getattr(args, "notebooks", None):            # notebooks: as repo paths
        args.notebooks = [os.path.relpath(os.path.abspath(path), REPO) for path in args.notebooks]
    os.chdir(REPO)
    if args.command == "run":
        if args.platform == "colab":
            colab_login_from_environment()
        sys.exit(run(args))
    if args.command == "resume":
        sys.exit(resume(args))
    if args.command == "ingest":
        sys.exit(ingest(args))
    if args.command == "results":
        sys.exit(results(args))
    watchdog(args)


if __name__ == "__main__":
    main()
