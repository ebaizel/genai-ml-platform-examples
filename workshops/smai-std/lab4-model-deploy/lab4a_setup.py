"""Reusable setup helpers for SageMaker Projects + GitHub Actions CI/CD labs (Lab 4A, reusable for 4C).

Design rules
- Every ``ensure_*`` function checks for existing state first and returns it unchanged if present.
- Nothing here prints or stores a token. Tokens travel via stdin, environment variables of a child
  process, or a bearer header, never argv, git remotes or .git/config.
- Lab-specific values live in ``LabConfig``; the code never hard-codes the 4A names.

"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

API = "https://api.github.com"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# Jupyter kernels can set CLICOLOR_FORCE, which makes gh colour its output even when piped. Always turn it off.
GH_ENV = {"NO_COLOR": "1", "CLICOLOR_FORCE": "0", "GH_FORCE_TTY": "", "GH_PAGER": "cat", "GH_PROMPT_DISABLED": "1"}


def gh_env(**extra) -> dict:
    env = {**os.environ, **GH_ENV, **extra}
    return {k: v for k, v in env.items() if not (k in ("GH_FORCE_TTY", "GH_PROMPT_DISABLED") and not v)}


def token_scopes(token: str) -> set:
    """OAuth scopes of a GitHub token, from the X-OAuth-Scopes header. Empty for fine-grained and app tokens."""
    req = urllib.request.Request(f"{API}/user", headers={"Authorization": f"Bearer {token}",
                                                         "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        h = r.headers.get("X-OAuth-Scopes", "")
    return {x.strip() for x in h.split(",") if x.strip()}
REQUIRED_SCOPES = {"repo", "workflow"}


# --------------------------------------------------------------------------- config
@dataclass
class LabConfig:
    github_owner: str
    build_repo: str = "model-build-repo"
    deploy_repo: str = "model-deploy-repo"
    project_name: str = "bank-classification-mlops"      # 1-32 chars
    model_name: str = "bank-classification"
    seed_code_kind: str = "classification"
    deploy_workflow: str = "deploy.yml"
    connection_name: str = "bank-classification-connection"
    oidc_stack_name: str = "github-oidc-role-stack"
    oidc_template_url: str = ("https://static.us-east-1.prod.workshops.aws/public/"
                              "874c5b6e-4fd6-4974-af22-08ee7fb5f0a9/static/assets/github-oidc-role.yaml")
    project_template: str = "S3_classification_template.yaml"
    mlflow_name_hint: str = ""   # optional; the MLflowAppArn stack output is preferred
    deploy_instance: str = "ml.m5.large"
    pat_secret_name: str = "github/pat-for-workflow-trigger"   # fixed by the OIDC template
    actions_secret_name: str = "OIDC_ROLE_GITHUB_WORKFLOW"
    lambda_role_name: str = "AmazonSageMakerServiceCatalogProductsLambdaRole"
    iceberg_tables: tuple = ("bank_marketing.training_data", "bank_marketing.evaluation_data")
    branch: str = "main"
    # "4a": S3_classification_template, GitHub Actions + OIDC + CDK. "4c": S3_model_build_deploy_template,
    # CodePipeline/CodeBuild through the CodeConnection (no OIDC role, Actions secrets, token secret or Lambda).
    lab: str = "4a"
    # 4C only: True once the AWS Connector app's "Only select repositories" includes the 4C repos (see preflight).
    connector_has_repos: bool = False
    # Role CloudFormation assumes to launch the project template. None (the default) launches it with the caller's
    # own permissions, as the Studio console does; the workshop grants userA exactly those. Don't set this to
    # AmazonSageMakerServiceCatalogProductsCloudformationRole: it may only manage Lambda functions named sagemaker-*,
    # and the template's deploy Lambda gets a generated SP-* name.
    project_launch_role_name: Optional[str] = None
    workdir: str = field(default_factory=lambda: os.path.expanduser("~/lab4a/repos"))

    @property
    def model_package_group(self) -> str:
        return f"{self.model_name}-model-group"

    @property
    def endpoint_name(self) -> str:           # from deploy_endpoint_stack.py: f"{MODEL_PACKAGE_GROUP_NAME}-endpoint"
        return f"{self.model_package_group}-endpoint"

    @property
    def endpoint_stack(self) -> str:          # app.py: f"{MODEL_PACKAGE_GROUP_NAME}-endpoint-stack"
        return f"{self.model_package_group}-endpoint-stack"

    @property
    def build_config(self) -> str:
        return f"models/{self.model_name}/config/pipeline_config.json"

    @property
    def deploy_config(self) -> str:
        return f"models/{self.model_name}/config/deploy_config.json"

    def validate(self) -> None:
        if not 1 <= len(self.project_name) <= 32:
            raise ValueError("project_name must be 1-32 characters")
        if not re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?", self.github_owner or ""):
            raise ValueError("Set github_owner to your GitHub username or organization")


def lab4c_config(github_owner: str, **overrides) -> "LabConfig":
    """Lab 4C (Llama 3.2 fine-tuning) defaults. Reuses Lab 4A's CodeConnection."""
    base = dict(github_owner=github_owner, lab="4c",
                build_repo="fine-tuning-mlops-project-build-repo", deploy_repo="fine-tuning-mlops-project-deploy-repo",
                project_name="fine-tuning-mlops-project", model_name="llama-finetuning",
                project_template="S3_model_build_deploy_template.yaml",
                workdir=os.path.expanduser("~/lab4c/repos"))
    base.update(overrides)
    return LabConfig(**base)


class PreflightError(RuntimeError):
    """A fix-it message for the participant. Jupyter shows only the message, not a Python traceback."""

    def _render_traceback_(self):
        return ["", "STOPPED: " + str(self), ""]


def _denied(e) -> bool:
    code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
    return code in ("AccessDenied", "AccessDeniedException", "UnauthorizedOperation")


def redact(text: str, *secrets: str) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


# --------------------------------------------------------------------------- GitHub backends
class GitHubBackend:
    """Common interface. Callers never care which implementation they hold."""
    name = "abstract"

    def login(self) -> str: raise NotImplementedError
    def user_id(self) -> int: raise NotImplementedError
    def scopes(self) -> set: raise NotImplementedError
    def owner_type(self, owner: str) -> str: raise NotImplementedError          # "User" | "Organization"
    def repo_exists(self, owner: str, repo: str) -> bool: raise NotImplementedError
    def create_repo(self, owner: str, repo: str, description: str, is_org: bool, auto_init: bool = True) -> None:
        raise NotImplementedError
    def repo_is_empty(self, owner: str, repo: str) -> bool: raise NotImplementedError   # no commits at all
    def secret_names(self, owner: str, repo: str) -> set: raise NotImplementedError
    def set_secret(self, owner: str, repo: str, name: str, value: str) -> None: raise NotImplementedError
    def latest_run(self, owner: str, repo: str) -> Optional[dict]: raise NotImplementedError
    def delete_repo(self, owner: str, repo: str) -> bool: raise NotImplementedError
    def token(self) -> str: raise NotImplementedError                            # for the stack parameter only
    def git_env(self) -> dict: raise NotImplementedError                         # env for child git processes
    def get_json(self, path: str): raise NotImplementedError                     # GitHub REST GET, parsed
    def prepare_git(self) -> None: pass


class GhCliBackend(GitHubBackend):
    name = "gh"

    def __init__(self, run: Callable = subprocess.run):
        self._run = run

    def _gh(self, *args, input=None, check=True):
        p = self._run(["gh", *args], input=input, capture_output=True, text=True, env=gh_env())
        if check and p.returncode != 0:
            raise RuntimeError(f"gh {' '.join(args[:2])} failed: {p.stderr.strip()[:300]}")
        return p

    def get_json(self, path):
        return self._api(path)

    def _api(self, path, *extra):
        return json.loads(self._gh("api", path, *extra).stdout or "null")

    def login(self): return self._api("/user")["login"]
    def user_id(self): return self._api("/user")["id"]

    def scopes(self):
        return token_scopes(self.token())

    def owner_type(self, owner): return self._api(f"/users/{owner}")["type"]

    def repo_exists(self, owner, repo):
        return self._gh("api", f"/repos/{owner}/{repo}", check=False).returncode == 0

    def create_repo(self, owner, repo, description, is_org, auto_init=True):
        # Owner prefix is accepted for personal accounts too. gh creates the initial commit with --add-readme.
        self._gh("repo", "create", f"{owner}/{repo}", "--private", *(["--add-readme"] if auto_init else []),
                 "--description", description)

    def repo_is_empty(self, owner, repo):
        p = self._gh("api", f"/repos/{owner}/{repo}/commits?per_page=1", check=False)
        if p.returncode == 0:
            return False
        if "empty" in (p.stdout + p.stderr).lower():
            return True
        raise RuntimeError(f"gh api /repos/{owner}/{repo}/commits failed: {p.stderr.strip()[:200]}")

    def secret_names(self, owner, repo):
        return {s["name"] for s in self._api(f"/repos/{owner}/{repo}/actions/secrets")["secrets"]}

    def set_secret(self, owner, repo, name, value):
        self._gh("secret", "set", name, "--repo", f"{owner}/{repo}", input=value)   # value via stdin

    def latest_run(self, owner, repo):
        out = self._gh("run", "list", "--repo", f"{owner}/{repo}", "--limit", "1",
                       "--json", "name,status,conclusion,url,databaseId").stdout
        runs = json.loads(out or "[]")
        return runs[0] if runs else None

    def delete_repo(self, owner, repo):
        return self._gh("repo", "delete", f"{owner}/{repo}", "--yes", check=False).returncode == 0

    def token(self): return self._gh("auth", "token").stdout.strip()

    def git_env(self): return {}

    def prepare_git(self):
        # Writes a credential helper to ~/.gitconfig. It stores no token.
        self._gh("auth", "setup-git")


class RestBackend(GitHubBackend):
    name = "rest"

    def __init__(self, pat: str, session=None):
        import requests
        self._pat = pat
        self._s = session or requests.Session()
        self._s.headers.update({"Authorization": f"Bearer {pat}",
                                "Accept": "application/vnd.github+json",
                                "X-GitHub-Api-Version": "2022-11-28"})
        self._user = None

    def _req(self, method, path, ok=(200, 201, 204), **kw):
        r = self._s.request(method, f"{API}{path}", **kw)
        if r.status_code not in ok:
            raise RuntimeError(redact(f"GitHub {method} {path} -> {r.status_code}: {r.text[:300]}", self._pat))
        return r

    def get_json(self, path):
        return self._req("GET", path).json()

    def _me(self):
        if self._user is None:
            self._user = self._req("GET", "/user")
        return self._user

    def login(self): return self._me().json()["login"]
    def user_id(self): return self._me().json()["id"]

    def scopes(self):
        h = self._me().headers.get("X-OAuth-Scopes", "")
        return {s.strip() for s in h.split(",") if s.strip()}      # empty for fine-grained tokens

    def owner_type(self, owner): return self._req("GET", f"/users/{owner}").json()["type"]
    def repo_exists(self, owner, repo): return self._req("GET", f"/repos/{owner}/{repo}", ok=(200, 404)).status_code == 200

    def create_repo(self, owner, repo, description, is_org, auto_init=True):
        path = f"/orgs/{owner}/repos" if is_org else "/user/repos"
        self._req("POST", path, json={"name": repo, "description": description, "private": True,
                                      "auto_init": auto_init})

    def repo_is_empty(self, owner, repo):
        return self._req("GET", f"/repos/{owner}/{repo}/commits?per_page=1", ok=(200, 409)).status_code == 409

    def secret_names(self, owner, repo):
        return {s["name"] for s in self._req("GET", f"/repos/{owner}/{repo}/actions/secrets").json()["secrets"]}

    def set_secret(self, owner, repo, name, value):
        from nacl import encoding, public
        pk = self._req("GET", f"/repos/{owner}/{repo}/actions/secrets/public-key").json()
        box = public.SealedBox(public.PublicKey(pk["key"].encode(), encoding.Base64Encoder()))
        enc = base64.b64encode(box.encrypt(value.encode())).decode()
        self._req("PUT", f"/repos/{owner}/{repo}/actions/secrets/{name}",
                  json={"encrypted_value": enc, "key_id": pk["key_id"]})

    def latest_run(self, owner, repo):
        runs = self._req("GET", f"/repos/{owner}/{repo}/actions/runs?per_page=1").json()["workflow_runs"]
        if not runs:
            return None
        r = runs[0]
        return {"name": r["name"], "status": r["status"], "conclusion": r["conclusion"],
                "url": r["html_url"], "databaseId": r["id"]}

    def delete_repo(self, owner, repo):
        return self._req("DELETE", f"/repos/{owner}/{repo}", ok=(204, 403, 404)).status_code == 204

    def token(self): return self._pat

    def git_env(self):
        # Child-process environment only. Not written to .git/config or the remote URL.
        basic = base64.b64encode(f"x-access-token:{self._pat}".encode()).decode()
        return {"GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}"}


# --------------------------------------------------------------------------- gh install + backend choice
def _gh_on_path() -> bool:
    return shutil.which("gh") is not None


def install_gh(bin_dir: str = os.path.expanduser("~/.local/bin"), log=print) -> bool:
    """Try the official release binary, then conda-forge. Returns True if `gh` is on PATH afterwards."""
    import platform
    os.makedirs(bin_dir, exist_ok=True)
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    if _gh_on_path():
        return True
    arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64"
    try:
        meta = json.load(urllib.request.urlopen("https://api.github.com/repos/cli/cli/releases/latest", timeout=30))
        asset = next(a for a in meta["assets"] if a["name"].endswith(f"_linux_{arch}.tar.gz"))
        with tempfile.TemporaryDirectory() as d:
            tgz = os.path.join(d, "gh.tgz")
            urllib.request.urlretrieve(asset["browser_download_url"], tgz)
            with tarfile.open(tgz) as t:
                member = next(m for m in t.getmembers() if m.name.endswith("/bin/gh"))
                member.name = "gh"
                t.extract(member, bin_dir)
        os.chmod(os.path.join(bin_dir, "gh"), 0o755)
        log("gh installed from release binary")
    except Exception as e:                                                     # noqa: BLE001
        log(f"release download failed ({type(e).__name__}); trying conda-forge")
        tool = shutil.which("mamba") or shutil.which("conda")
        if tool:
            subprocess.run([tool, "install", "-y", "-q", "-c", "conda-forge", "gh"], check=False,
                           capture_output=True, text=True)
    return _gh_on_path()


def gh_device_login(scopes=("repo", "workflow"), wait_seconds: int = 900, log=print) -> bool:
    """Start `gh auth login --web` in the background, show the one-time code, and wait until it completes.
    The code is short-lived and useless without the browser approval, so printing it is safe. If gh exits
    without logging in, show its output instead of waiting."""
    if gh_authenticated():
        log("gh is already logged in")
        return True
    logf = os.path.expanduser("~/.lab4a-gh-login.log")
    cmd = ("yes '' | gh auth login --hostname github.com --git-protocol https --web --skip-ssh-key "
           f"--scopes {','.join(scopes)}")
    with open(logf, "w") as out:
        proc = subprocess.Popen(["bash", "-c", cmd], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=gh_env(GH_BROWSER="true", CI="true", TERM="dumb", GH_PROMPT_DISABLED=""),
                                start_new_session=True)
    log("Starting GitHub login...")
    code, start = None, time.time()
    while time.time() - start < wait_seconds:
        text = ANSI.sub("", open(logf).read())
        if not code:
            m = re.search(r"one-time code: ([A-Z0-9]{4}-[A-Z0-9]{4})", text)
            if m:
                code = m.group(1)
                log(f"Open https://github.com/login/device and enter the code {code}")
                log(f"Approve the scopes {', '.join(scopes)} for the account that owns (or administers) the repos.")
            elif time.time() - start > 30:
                proc.kill()
                raise PreflightError("gh didn't print a login code within 30 seconds. Its output:\n"
                                     + (text.strip() or "(nothing)") + "\nAlternative: open a terminal, run "
                                     "`gh auth login --scopes repo,workflow`, then re-run this cell.")
        if gh_authenticated():
            log("gh login complete")
            return True
        if proc.poll() is not None and not gh_authenticated():
            raise PreflightError("gh login ended without signing in. Its output:\n" + (text.strip() or "(nothing)")
                                 + "\nRe-run this cell, or open a terminal and run `gh auth login --scopes repo,workflow`.")
        time.sleep(3)
    proc.kill()
    raise PreflightError("Timed out waiting for the browser approval. Re-run this cell.")


def gh_authenticated(run: Callable = subprocess.run) -> bool:
    return _gh_on_path() and run(["gh", "auth", "status"], capture_output=True, text=True, env=gh_env()).returncode == 0


def choose_backend(prefer_gh: bool = True, pat_prompt: Optional[Callable[[], str]] = None,
                   run: Callable = subprocess.run, log=print) -> GitHubBackend:
    """gh if installed (or installable) and authenticated with sufficient scopes; else REST with a classic PAT."""
    if prefer_gh and (_gh_on_path() or install_gh(log=log)):
        if gh_authenticated(run):
            b = GhCliBackend(run)
            missing = REQUIRED_SCOPES - b.scopes()
            if not missing:
                log("GitHub backend: gh CLI")
                return b
            log(f"gh is logged in but lacks scopes {sorted(missing)}. Run: gh auth refresh -s repo,workflow")
        else:
            log("gh found but not logged in. Run: gh auth login --scopes repo,workflow  (device flow)")
    if pat_prompt is None:
        raise PreflightError("No usable GitHub auth. Log in with gh (see messages above) or supply a classic PAT.")
    log("GitHub backend: REST API with PAT")
    return RestBackend(pat_prompt().strip())


# --------------------------------------------------------------------------- preflight
@dataclass
class Check:
    name: str
    ok: bool
    fix: str = ""
    detail: str = ""


def report(checks: list, log=print) -> None:
    for c in checks:
        log(f"{'OK  ' if c.ok else 'FAIL'} {c.name}" + (f": {c.detail}" if c.detail else ""))
        if not c.ok and c.fix:
            log(f"       fix: {c.fix}")
    if not all(c.ok for c in checks):
        raise PreflightError("Preflight failed. Nothing was created. Fix the items above and re-run.")


def check_github(cfg: LabConfig, gh: GitHubBackend) -> list:
    out = []
    scopes = gh.scopes()
    if gh.name == "gh" and not scopes:
        out.append(Check("GitHub token scopes", False, "Run: gh auth refresh -s repo,workflow"))
    elif not scopes:
        out.append(Check("GitHub token type", False, "Fine-grained tokens are rejected. Create a CLASSIC token "
                         "with repo + workflow scopes."))
    elif not REQUIRED_SCOPES <= scopes:
        out.append(Check("GitHub token scopes", False,
                         f"Have {sorted(scopes)}; need repo and workflow.", ""))
    else:
        out.append(Check("GitHub token scopes", True, detail=",".join(sorted(scopes))))
    if len(gh.token()) < 40:
        out.append(Check("Token length >= 40 (OIDC stack MinLength)", False, "Use a classic PAT or gh device-flow token."))
    login, kind = gh.login(), gh.owner_type(cfg.github_owner)
    ok = kind == "Organization" or cfg.github_owner.lower() == login.lower()
    out.append(Check("GitHub owner matches token", ok,
                     f"{cfg.github_owner} is a personal account but you are logged in as {login}. Set github_owner={login}.",
                     f"{cfg.github_owner} is {'an organization' if kind == 'Organization' else 'a personal account'}"))
    return out


def stack_status(cfn, name: str) -> Optional[dict]:
    from botocore.exceptions import ClientError
    try:
        return cfn.describe_stacks(StackName=name)["Stacks"][0]
    except ClientError as e:
        if "does not exist" in str(e):
            return None
        raise


def existing_oidc_provider_arn(iam) -> Optional[str]:
    """Returns the provider ARN, None if there is none, or the string 'unknown' if this role may not list them."""
    try:
        providers = iam.list_open_id_connect_providers()["OpenIDConnectProviderList"]
    except Exception as e:                                                      # noqa: BLE001
        if _denied(e):
            return "unknown"
        raise
    for p in providers:
        if p["Arn"].endswith("token.actions.githubusercontent.com"):
            return p["Arn"]
    return None


def fetch_template(url: str) -> str:
    return urllib.request.urlopen(url, timeout=30).read().decode()


def template_supports_existing_provider(body: str) -> bool:
    return "ExistingOIDCProviderArn" in body


def check_oidc_provider(cfg: LabConfig, iam, cfn, template_body: Optional[str] = None) -> Check:
    st = stack_status(cfn, cfg.oidc_stack_name)
    if st and (st["StackStatus"].endswith("_FAILED") or st["StackStatus"] == "ROLLBACK_COMPLETE"):
        return Check("OIDC stack state", False,
                     f"{cfg.oidc_stack_name} is {st['StackStatus']}. Delete the stack, then re-run.")
    if st and oidc_stack_drift(cfg, st):
        return Check("OIDC stack trusts the configured repos", False, oidc_drift_message(cfg, oidc_stack_drift(cfg, st)))
    arn = None if st else existing_oidc_provider_arn(iam)
    if arn == "unknown":
        return Check("GitHub OIDC provider", True, detail="can't list providers as this role; checked when the stack is created")
    if arn and not st:
        body = template_body if template_body is not None else fetch_template(cfg.oidc_template_url)
        if template_supports_existing_provider(body):
            return Check("GitHub OIDC provider", True, detail="exists; the stack will reuse it")
        return Check("GitHub OIDC provider", False,
                     "A provider already exists outside this stack and this version of github-oidc-role.yaml "
                     "always creates one, so it would fail. Delete the provider if nothing else uses it, or use a "
                     "template version with the ExistingOIDCProviderArn parameter.")
    return Check("GitHub OIDC provider", True, detail="existing stack reused" if st else "none present")


def check_oidc_role_creatable(cfg: LabConfig, vals: dict, iam, cfn=None) -> Check:
    """In a Workshop Studio event, GitHubActionsOIDCRole can only be created with the participant boundary
    attached (static/iam_policy.json, Sid IamLabRolesRequireBoundary). Without that policy the OIDC stack is
    guaranteed to roll back on iam:CreateRole, so stop before creating anything."""
    name = "Can create the GitHub OIDC role"
    if cfn is not None and stack_status(cfn, cfg.oidc_stack_name):
        return Check(name, True, detail="stack already exists")
    try:
        iam.get_role(RoleName="GitHubActionsOIDCRole")
        return Check(name, True, detail="role already exists")
    except iam.exceptions.NoSuchEntityException:
        pass
    except Exception as e:                                                      # noqa: BLE001
        if not _denied(e):
            raise
    if not vals.get("is_event"):
        return Check(name, True, detail="own account, no boundary needed")
    if vals.get("boundary_verified") is False or not vals.get("boundary"):
        return Check(name, False,
                     "This event's workshop stack has no participant boundary policy, but the participant role only "
                     "allows iam:CreateRole with that boundary, so the OIDC stack would fail. This is a workshop stack "
                     "bug, not something you can fix from the notebook. Tell the event facilitator: "
                     "'participant-boundary policy missing from ai-lifecycle-main (removed in commit b9f960f6)'.")
    detail = f"boundary {vals['boundary'].rsplit('/', 1)[-1]}"
    if vals.get("boundary_verified") is None:
        detail += " (can't verify it exists as this role)"
    return Check(name, True, detail=detail)


def athena_count(session, table: str, bucket: str, timeout: int = 120) -> int:
    ath = session.client("athena")
    qid = ath.start_query_execution(QueryString=f"SELECT count(*) FROM {table}",
                                    ResultConfiguration={"OutputLocation": f"s3://{bucket}/athena-preflight/"}
                                    )["QueryExecutionId"]
    end = time.time() + timeout
    while time.time() < end:
        st = ath.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if st["State"] == "SUCCEEDED":
            return int(ath.get_query_results(QueryExecutionId=qid)["ResultSet"]["Rows"][1]["Data"][0]["VarCharValue"])
        if st["State"] in ("FAILED", "CANCELLED"):
            raise RuntimeError(st.get("StateChangeReason", st["State"]))
        time.sleep(2)
    raise TimeoutError(f"Athena query for {table} timed out")


def check_tables(cfg: LabConfig, session, bucket: Optional[str]) -> list:
    if not bucket:
        return [Check("Lab 2 tables", False, "DataBucketName not found; cannot query Athena.")]
    out = []
    for t in cfg.iceberg_tables:
        try:
            n = athena_count(session, t, bucket)
            out.append(Check(f"{t} non-empty", n > 0,
                             "Run lab-2-traditional-ml-iceberg-registration.ipynb, then re-run.", f"{n} rows"))
        except Exception as e:                                                  # noqa: BLE001
            out.append(Check(f"{t} readable", False, "Finish Lab 2 first.", str(e)[:150]))
    return out


# --------------------------------------------------------------------------- AWS discovery
# TODO(stack change): read these from SSM Parameter Store once the workshop stack writes them.
def discover_aws_values(cfg: LabConfig, session) -> dict:
    """All values come from CloudFormation outputs/parameters of the workshop stacks. IAM reads are optional:
    the Studio execution role (userA) usually has none."""
    cfn, sm, iam, sts = (session.client(x) for x in ("cloudformation", "sagemaker", "iam", "sts"))
    outputs, params = {}, {}
    for page in cfn.get_paginator("describe_stacks").paginate():
        for st in page["Stacks"]:
            if st["StackStatus"].endswith("_COMPLETE") and "DELETE" not in st["StackStatus"]:
                for o in st.get("Outputs", []):
                    outputs.setdefault(o["OutputKey"], o["OutputValue"])
                if "DataBucketName" in {o["OutputKey"] for o in st.get("Outputs", [])}:
                    for q in st.get("Parameters", []):
                        params.setdefault(q["ParameterKey"], q.get("ParameterValue"))
    ident = sts.get_caller_identity()
    acct = ident["Account"]
    prefix = params.get("ProjectName") or "smai-genai-ml-std"
    # Workshop Studio events stage assets in a ws-event-* bucket; own-account deploys do not.
    is_event = ("WSParticipantRole" in ident["Arn"] or "ParticipantBoundaryPolicyArn" in outputs
                or str(params.get("AssetsBucketName", "")).startswith("ws-event-"))
    boundary, boundary_verified = outputs.get("ParticipantBoundaryPolicyArn", ""), None
    if boundary:
        boundary_verified = True
    elif is_event:
        boundary = f"arn:aws:iam::{acct}:policy/{prefix}-participant-boundary"
        try:
            iam.get_policy(PolicyArn=boundary)
            boundary_verified = True
        except Exception as e:                                                  # noqa: BLE001
            boundary_verified = None if _denied(e) else False
    launch_role = (f"arn:aws:iam::{acct}:role/service-role/{cfg.project_launch_role_name}"
                   if cfg.project_launch_role_name else None)
    return {"data_bucket": outputs.get("DataBucketName"),
            "pipeline_role": outputs.get("UserAExecutionRoleArn"),
            "mlflow_arn": outputs.get("MLflowAppArn") or _find_mlflow_arn(cfg, sm),
            "boundary": boundary if is_event else "", "boundary_verified": boundary_verified,
            "launch_role": launch_role, "is_event": is_event, "caller": ident["Arn"],
            # The workshop stack's ProjectName, NOT the SageMaker project name. The deploy seed code uses it to find
            # the <ProjectName>-inference-capture queue; a wrong value deploys the endpoint with capture disabled.
            "workshop_project": params.get("ProjectName") or prefix,
            # Workshop Studio copies the event's own build of the content repo to this bucket. The participant (not
            # the Studio role) can read it, which is all the OIDC "Launch stack" link needs.
            "event_assets_root": (f"{params['AssetsBucketName']}/{str(params['AssetsBucketPrefix']).split('/')[0]}/"
                                  if is_event and params.get("AssetsBucketName") and params.get("AssetsBucketPrefix")
                                  else None),
            "account": acct, "region": session.region_name}


def _find_mlflow_arn(cfg: LabConfig, sm) -> Optional[str]:
    for op in ("list_mlflow_apps", "list_mlflow_tracking_servers"):
        if not hasattr(sm, op):
            continue
        try:
            resp = getattr(sm, op)()
        except Exception:                                                       # noqa: BLE001
            continue
        for items in (v for v in resp.values() if isinstance(v, list)):
            for it in items:
                name = next((v for k, v in it.items() if k.endswith("Name")), "")
                arn = next((v for k, v in it.items() if k.endswith("Arn")), "")
                if (not cfg.mlflow_name_hint or cfg.mlflow_name_hint in name) and arn:
                    return arn
    return None


def check_boto3_supports_template_projects(session) -> Check:
    """sagemaker.create_project only accepts TemplateProviders (S3/CloudFormation templates) in recent botocore;
    older versions require Service Catalog provisioning details."""
    import botocore
    members = session.client("sagemaker").meta.service_model.operation_model("CreateProject").input_shape.members
    return Check("boto3 supports S3-template projects", "TemplateProviders" in members,
                 "Run: %pip install -q -U boto3 botocore  then restart the kernel and re-run.",
                 f"botocore {botocore.__version__}")


def check_aws_values(vals: dict) -> list:
    labels = {"data_bucket": "DataBucketName", "pipeline_role": "Pipeline role (UserAExecutionRoleArn)",
              "mlflow_arn": "MLflow ARN"}
    return [Check(f"Found {label}", bool(vals.get(k)), f"Could not discover {label}; check Lab 1-2 completed.")
            for k, label in labels.items()]


# --------------------------------------------------------------------------- ensure_* (idempotent)
# Wording GitHub uses when an organization hasn't granted the token's app access (or requires SSO authorization).
# Not verified against every GitHub error; the match is deliberately broad and only changes the message shown.
_ORG_ACCESS_HINTS = ("could not resolve to an organization", "resource not accessible", "oauth app",
                     "saml", "sso", "forbidden", "403", "404", "not found")


def org_access_message(owner: str, err: Exception) -> str:
    return (f"GitHub wouldn't let the token create a repository in {owner}. Most often the organization hasn't "
            f"granted access to the GitHub CLI: open https://github.com/settings/applications > Authorized OAuth Apps "
            f"> GitHub CLI > Organization access, choose Grant next to {owner}, then run this cell again. With a "
            f"personal access token, authorize the token for the organization (Configure SSO) instead. "
            f"GitHub said: {str(err).strip()[:200]}")


def ensure_repos(cfg: LabConfig, gh: GitHubBackend, log=print) -> None:
    is_org = gh.owner_type(cfg.github_owner) == "Organization"
    descs = (("Fine-tuning build pipeline (Lab 4C)", "Fine-tuning deployment (Lab 4C)") if cfg.lab == "4c" else
             ("Shared build and training pipelines, one folder per model",
              "Shared deployment pipelines, one folder per model"))
    for repo, desc in zip((cfg.build_repo, cfg.deploy_repo), descs):
        if gh.repo_exists(cfg.github_owner, repo):
            log(f"= {cfg.github_owner}/{repo} exists")
        else:
            # Lab 4C's seed check-in (an AWS-provided CodeBuild job) runs `git init` and pushes to the repo, so the
            # repo must have no commits. Lab 4A's template clones first, so an initial README is fine there.
            try:
                gh.create_repo(cfg.github_owner, repo, desc, is_org, auto_init=cfg.lab != "4c")
            except RuntimeError as e:
                if is_org and any(h in str(e).lower() for h in _ORG_ACCESS_HINTS):
                    raise PreflightError(org_access_message(cfg.github_owner, e)) from e
                raise
            log(f"+ created {cfg.github_owner}/{repo}")


def _wait_stack(cfn, name, poll=10):
    while True:
        st = cfn.describe_stacks(StackName=name)["Stacks"][0]
        if not st["StackStatus"].endswith("IN_PROGRESS"):
            return st
        time.sleep(poll)


OIDC_DRIFT_PARAMS = ("GitHubOrgName", "GitHubBuildRepoName", "GitHubDeployRepoName")


def oidc_stack_drift(cfg: LabConfig, st: dict) -> dict:
    """Parameters whose deployed value differs from the config (the trust policy is built from these)."""
    want = {"GitHubOrgName": cfg.github_owner, "GitHubBuildRepoName": cfg.build_repo,
            "GitHubDeployRepoName": cfg.deploy_repo}
    have = {p["ParameterKey"]: p.get("ParameterValue") for p in st.get("Parameters", [])}
    return {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}


def oidc_drift_message(cfg: LabConfig, drift: dict) -> str:
    return (f"{cfg.oidc_stack_name} trusts different repositories than this notebook is configured for ("
            + ", ".join(f"{k}: deployed {a!r}, configured {b!r}" for k, (a, b) in drift.items())
            + "). Its trust policy can't be changed in place in a Workshop Studio event. Either set the notebook "
              "back to the deployed values, or delete the stack (cleanup cell, or CloudFormation console) and "
              "re-run so it is recreated for the new repositories.")


def oidc_stack_plan(cfg: LabConfig, cfn, vals: dict) -> str:
    """'reuse' if the stack exists, 'console' in an event when this notebook runs as the Studio role (which may
    not create IAM roles), else 'create'."""
    if stack_status(cfn, cfg.oidc_stack_name):
        return "reuse"
    if vals.get("is_event") and "WSParticipantRole" not in vals.get("caller", ""):
        return "console"
    return "create"


def oidc_console_link(cfg: LabConfig, session, vals: dict) -> str:
    """Console quick-create link with every parameter filled in except the token. CloudFormation reads the template
    with the credentials of whoever opens the link, so in an event it points at the event's own copy of
    github-oidc-role.yaml (static/assets/ in the assets bucket), which the participant can read. Elsewhere the
    template is copied to the data bucket first."""
    from urllib.parse import quote
    region = vals["region"]
    root = vals.get("event_assets_root")
    if root:
        bucket, prefix = root.split("/", 1)
        turl = f"https://{bucket}.s3.{region}.amazonaws.com/{prefix}static/assets/github-oidc-role.yaml"
    else:
        key = "lab4a/github-oidc-role.yaml"
        session.client("s3").put_object(Bucket=vals["data_bucket"], Key=key,
                                        Body=fetch_template(cfg.oidc_template_url).encode())
        turl = f"https://{vals['data_bucket']}.s3.{region}.amazonaws.com/{key}"
    q = {"templateURL": turl, "stackName": cfg.oidc_stack_name, "param_GitHubOrgName": cfg.github_owner,
         "param_GitHubBuildRepoName": cfg.build_repo, "param_GitHubDeployRepoName": cfg.deploy_repo,
         "param_PermissionsBoundaryArn": vals.get("boundary", "")}
    return (f"https://{region}.console.aws.amazon.com/cloudformation/home?region={region}"
            "#/stacks/quickcreate?" + "&".join(f"{k}={quote(str(v), safe='')}" for k, v in q.items()))


def ensure_oidc_stack(cfg: LabConfig, gh: GitHubBackend, cfn, boundary: str, log=print, iam=None,
                      console_link: Optional[str] = None) -> str:
    """Create the OIDC stack if absent, update its trust parameters if the owner/repos changed, else reuse.
    Returns the role ARN."""
    from botocore.exceptions import ClientError
    st = stack_status(cfn, cfg.oidc_stack_name)
    if not st and console_link:
        raise PreflightError(
            "Create the GitHub OIDC stack as the workshop participant (the Studio role can't create IAM roles):\n"
            f"  1. Open: {console_link}\n"
            "  2. Paste your GitHub token into GitHubPAT. With gh, get it from a Studio terminal: ~/.local/bin/gh auth token\n"
            "  3. Tick 'I acknowledge that AWS CloudFormation might create IAM resources' and choose Create stack.\n"
            "  4. When the stack is CREATE_COMPLETE, re-run this cell.")
    if not st:
        body = fetch_template(cfg.oidc_template_url)
        params = {"GitHubOrgName": cfg.github_owner, "GitHubBuildRepoName": cfg.build_repo,
                  "GitHubDeployRepoName": cfg.deploy_repo, "GitHubPAT": gh.token(),
                  "PermissionsBoundaryArn": boundary or ""}
        if template_supports_existing_provider(body) and iam is not None:
            found = existing_oidc_provider_arn(iam)
            params["ExistingOIDCProviderArn"] = found if found and found != "unknown" else ""
        cfn.create_stack(StackName=cfg.oidc_stack_name, TemplateBody=body, Capabilities=["CAPABILITY_NAMED_IAM"],
                         Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()])
        log("Creating OIDC stack (2-3 min)...")
    else:
        st = _wait_stack(cfn, cfg.oidc_stack_name)
        drift = oidc_stack_drift(cfg, st)
        if drift:
            # Never update in place: Workshop Studio participants have no iam:UpdateAssumeRolePolicy (nor
            # cloudformation:ContinueUpdateRollback), so an update leaves the stack in UPDATE_ROLLBACK_FAILED.
            raise PreflightError(oidc_drift_message(cfg, drift))
    st = _wait_stack(cfn, cfg.oidc_stack_name)
    if st["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
        raise RuntimeError(f"{cfg.oidc_stack_name} is {st['StackStatus']}; see CloudFormation events.")
    return {o["OutputKey"]: o["OutputValue"] for o in st["Outputs"]}["GitHubActionsOIDCRoleArn"]


def ensure_actions_secrets(cfg: LabConfig, gh: GitHubBackend, role_arn: str, log=print) -> None:
    """Always (re)write the secret. GitHub never returns secret values, so an existing secret can't be checked and
    may point at a role from an earlier run or another account. Writing it makes no commit and starts no workflow,
    so a re-run still changes nothing observable."""
    for repo in (cfg.build_repo, cfg.deploy_repo):
        existed = cfg.actions_secret_name in gh.secret_names(cfg.github_owner, repo)
        gh.set_secret(cfg.github_owner, repo, cfg.actions_secret_name, role_arn)
        log(f"{'~' if existed else '+'} {repo}: {cfg.actions_secret_name} {'rewritten' if existed else 'set'}")


def ensure_connection(cfg: LabConfig, session, wait_seconds: int = 900, poll: int = 10, log=print) -> str:
    try:
        cc = session.client("codeconnections")
    except Exception:                                                           # noqa: BLE001
        cc = session.client("codestar-connections")
    arn, token = None, None
    while True:                                   # list_connections has no boto3 paginator
        kw = {"ProviderTypeFilter": "GitHub", **({"NextToken": token} if token else {})}
        page = cc.list_connections(**kw)
        for c in page["Connections"]:
            if c["ConnectionName"] == cfg.connection_name:
                arn = c["ConnectionArn"]
        token = page.get("NextToken")
        if not token:
            break
    if not arn:
        try:
            arn = cc.create_connection(ProviderType="GitHub", ConnectionName=cfg.connection_name,
                                       Tags=[{"Key": "sagemaker", "Value": "true"}])["ConnectionArn"]
        except cc.exceptions.ClientError as e:
            if e.response["Error"]["Code"] == "AccessDeniedException":
                raise PreflightError(
                    "Your role may not create CodeConnections. CreateConnection and TagResource cannot be scoped "
                    "to a connection ARN because the connection does not exist yet, so the participant policy "
                    "needs them on Resource '*' (workshop fix: static/iam_policy_services.json, statement "
                    "CodeConnectionsCreate). Ask the event facilitator, or create the connection by hand in the "
                    f"console with name {cfg.connection_name} and tag sagemaker=true, then re-run.") from e
            raise
    log(f"Connection: {arn}")
    status = cc.get_connection(ConnectionArn=arn)["Connection"]["ConnectionStatus"]
    if status != "AVAILABLE":
        log(f"ACTION: open https://{session.region_name}.console.aws.amazon.com/codesuite/settings/connections "
            f"-> {cfg.connection_name} -> Update pending connection -> Install a new app. Pick your GitHub owner, choose 'Only select repositories': "
            f"{cfg.build_repo}, {cfg.deploy_repo}, Install, then Connect.")
    end = time.time() + wait_seconds
    while status != "AVAILABLE" and time.time() < end:
        time.sleep(poll)
        status = cc.get_connection(ConnectionArn=arn)["Connection"]["ConnectionStatus"]
    if status != "AVAILABLE":
        raise TimeoutError(f"Connection is {status}. Finish the handshake and re-run this cell.")
    return arn


def ensure_lambda_secret_policy(cfg: LabConfig, session, is_event: bool, log=print) -> None:
    """The approval Lambda reads the token secret by its exact name (SecretId='github/pat-for-workflow-trigger').
    Workshop stacks attach SecretsManagerReadGitHubPAT to its role (assets/2-iam.yaml). Verify when this role can
    read IAM; attach only if missing and permitted. Scoped to the one secret, nothing wider."""
    iam = session.client("iam")
    name = "SecretsManagerReadGitHubPAT"
    try:
        present = name in iam.list_role_policies(RoleName=cfg.lambda_role_name)["PolicyNames"]
    except Exception as e:                                                      # noqa: BLE001
        if _denied(e):
            log(f"OK (not verifiable from Studio): the workshop stack attaches {name} to {cfg.lambda_role_name}. "
                "If the deploy never starts after you approve the model, check that policy first.")
            return
        raise
    if present:
        log(f"= {name} present on {cfg.lambda_role_name}")
        return
    region, acct = session.region_name, session.client("sts").get_caller_identity()["Account"]
    doc = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Action": "secretsmanager:GetSecretValue",
        "Resource": f"arn:aws:secretsmanager:{region}:{acct}:secret:{cfg.pat_secret_name}-*"}]}
    try:
        iam.put_role_policy(RoleName=cfg.lambda_role_name, PolicyName=name, PolicyDocument=json.dumps(doc))
        log(f"+ {name} attached to {cfg.lambda_role_name}")
    except Exception as e:                                                      # noqa: BLE001
        if not _denied(e):
            raise
        raise PreflightError(
            f"{cfg.lambda_role_name} has no {name} policy, so the approval Lambda can't read the token and the deploy "
            "never starts. An account admin must add this inline policy:\n" + json.dumps(doc, indent=2)) from e


# --------------------------------------------------------------------------- git + config patching
def git(gh: GitHubBackend, *args, cwd=None, secret: str = "") -> str:
    env = {**os.environ, **gh.git_env(), "GIT_TERMINAL_PROMPT": "0"}
    p = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(redact(f"git {args[0]} failed: {p.stderr[:500]}", secret, gh.git_env().get("GIT_CONFIG_VALUE_0", "")))
    return p.stdout


def patch_json(path: str, updates: dict) -> bool:
    """Merge `updates` into the JSON file. Returns True only if the file content changed."""
    cfg = json.load(open(path))
    new = {**cfg, **updates}
    if new == cfg:
        return False
    json.dump(new, open(path, "w"), indent=2)
    return True


def commit_push(gh: GitHubBackend, repo_path: str, message: str, log=print, paths=None) -> bool:
    """No-op (and no push, so no extra pipeline run) when there is nothing to commit."""
    git(gh, "add", *(paths or ["-A"]), cwd=repo_path)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo_path).returncode == 0:
        log("nothing to commit")
        return False
    git(gh, "commit", "-m", message, cwd=repo_path)
    git(gh, "push", "origin", "HEAD", cwd=repo_path)
    return True


# --------------------------------------------------------------------------- status
def show_build_status(cfg: LabConfig, gh: GitHubBackend, sm, log=print) -> None:
    r = gh.latest_run(cfg.github_owner, cfg.build_repo)
    if r:
        log(f"GitHub Actions ({cfg.build_repo}): {r['name']} {r['status']}/{r['conclusion']} {r['url']}")
    for p in _project_pipelines(cfg, sm)[:1]:
        ex = sm.list_pipeline_executions(PipelineName=p["PipelineName"], MaxResults=1)["PipelineExecutionSummaries"]
        if ex:
            log(f"SageMaker pipeline {p['PipelineName']}: {ex[0]['PipelineExecutionStatus']}")
    try:
        pkgs = sm.list_model_packages(ModelPackageGroupName=cfg.model_package_group, SortBy="CreationTime",
                                      SortOrder="Descending")["ModelPackageSummaryList"]
        for m in pkgs[:3]:
            log(f"  model package v{m.get('ModelPackageVersion')}: {m['ModelApprovalStatus']}")
    except Exception:                                                           # noqa: BLE001
        log("  model package group not created yet")


def show_deploy_status(cfg: LabConfig, gh: GitHubBackend, sm, log=print) -> None:
    r = gh.latest_run(cfg.github_owner, cfg.deploy_repo)
    if r:
        log(f"GitHub Actions ({cfg.deploy_repo}): {r['status']}/{r['conclusion']} {r['url']}")
    try:
        e = sm.describe_endpoint(EndpointName=cfg.endpoint_name)
        log(f"Endpoint {cfg.endpoint_name}: {e['EndpointStatus']}")
    except Exception:                                                           # noqa: BLE001
        log(f"Endpoint {cfg.endpoint_name}: not created yet")


# --------------------------------------------------------------------------- cleanup
def _wait_gone(cfn, name, poll=10, timeout=1200) -> str:
    end = time.time() + timeout
    while time.time() < end:
        st = stack_status(cfn, name)
        if not st:
            return "deleted"
        if not st["StackStatus"].endswith("IN_PROGRESS"):
            return st["StackStatus"]
        time.sleep(poll)
    return "timed out"


def cleanup(cfg: LabConfig, gh: GitHubBackend, session, vals: dict, confirm: bool = False,
            delete_repos: bool = False, log=print) -> None:
    """Dry run unless confirm=True. Deletes the endpoint stack, the project, the OIDC stack and the connection, and
    optionally the repos. The repos, OIDC stack and connection are shared by every model in the repo pair, so only
    delete them when no other model uses them. Each step is independent; failures are reported, not raised."""
    sm, cfn = session.client("sagemaker"), session.client("cloudformation")
    studio_in_event = vals.get("is_event") and "WSParticipantRole" not in vals.get("caller", "")
    plan = [f"stack {cfg.endpoint_stack} (the endpoint, created by deploy.yml)", f"project {cfg.project_name}",
            f"stack {cfg.oidc_stack_name}" + (" (you delete it in the console; see below)" if studio_in_event else ""),
            f"connection {cfg.connection_name}"]
    if delete_repos:
        plan += [f"GitHub repo {cfg.github_owner}/{r} (and every model in it)" for r in (cfg.build_repo, cfg.deploy_repo)]
    if not confirm:
        log("Dry run. Would delete:\n - " + "\n - ".join(plan) + "\nSet CONFIRM = True and re-run to delete.")
        return

    def step(label, fn):
        try:
            log(f"{label}: {fn()}")
        except Exception as e:                                                  # noqa: BLE001
            log(f"{label}: NOT deleted ({str(e)[:200]})")

    def drop_stack(name):
        if not stack_status(cfn, name):
            return "already gone"
        cfn.delete_stack(StackName=name)
        return _wait_gone(cfn, name)

    def drop_project():
        if project_status(sm, cfg.project_name) is None:
            return "already gone"
        sm.delete_project(ProjectName=cfg.project_name)
        end = time.time() + 1200
        while time.time() < end and (st := project_status(sm, cfg.project_name)) not in (None, "DeleteFailed"):
            time.sleep(15)
        return "deleted" if project_status(sm, cfg.project_name) is None else "DeleteFailed (see the project's stack events)"

    def drop_connection():
        cc = session.client("codeconnections")
        arns = [c["ConnectionArn"] for c in cc.list_connections(ProviderTypeFilter="GitHub")["Connections"]
                if c["ConnectionName"] == cfg.connection_name]
        for a in arns:
            cc.delete_connection(ConnectionArn=a)
        return "deleted" if arns else "already gone"

    step(f"stack {cfg.endpoint_stack}", lambda: drop_stack(cfg.endpoint_stack))   # CDKToolkit-* is shared; kept
    step(f"project {cfg.project_name}", drop_project)
    if studio_in_event:
        log(f"stack {cfg.oidc_stack_name}: the Studio role can't delete its IAM role. As the workshop participant, "
            "delete it in the CloudFormation console. That also deletes the token secret and the OIDC provider.")
    else:
        step(f"stack {cfg.oidc_stack_name}", lambda: drop_stack(cfg.oidc_stack_name))
    step(f"connection {cfg.connection_name}", drop_connection)
    if delete_repos:
        for r in (cfg.build_repo, cfg.deploy_repo):
            ok = gh.delete_repo(cfg.github_owner, r)
            log(f"repo {r}: {'deleted' if ok else 'NOT deleted (the token needs delete_repo: gh auth refresh -s delete_repo, or delete it on github.com)'}")
    log("Finally: revoke the GitHub token (gh auth logout, then github.com/settings/applications; or delete the PAT at "
        "github.com/settings/tokens), and uninstall the AWS Connector app (GitHub settings > Applications) if unused.")


# --------------------------------------------------------------------------- SageMaker project
def project_status(sm, name: str) -> Optional[str]:
    from botocore.exceptions import ClientError
    try:
        status = sm.describe_project(ProjectName=name)["ProjectStatus"]
        return None if status == "DeleteCompleted" else status      # a deleted project keeps reporting this
    except ClientError as e:
        if "does not exist" in str(e) or e.response["Error"]["Code"] == "ResourceNotFound":
            return None
        raise


def project_parameters(cfg: LabConfig, vals: dict, connection_arn: str) -> list:
    """Keys of the project template (S3_classification_template.yaml for 4A, S3_model_build_deploy_template.yaml for
    4C). SageMakerProjectName/Id are injected by SageMaker."""
    if cfg.lab == "4c":
        p = {"ModelBuildCodeRepositoryFullname": f"{cfg.github_owner}/{cfg.build_repo}",
             "ModelBuildCodeRepositoryBranch": cfg.branch,
             "ModelDeployCodeRepositoryFullname": f"{cfg.github_owner}/{cfg.deploy_repo}",
             "ModelDeployCodeRepositoryBranch": cfg.branch,
             "CodeConnectionArn": connection_arn,
             "SeedCodeBucketName": vals["data_bucket"]}
        return [{"Key": k, "Value": v} for k, v in p.items()]
    p = {"ModelName": cfg.model_name,
         "SeedCodeKind": cfg.seed_code_kind,
         "ModelBuildCodeRepositoryFullname": f"{cfg.github_owner}/{cfg.build_repo}",
         "ModelDeployCodeRepositoryFullname": f"{cfg.github_owner}/{cfg.deploy_repo}",
         "CodeConnectionArn": connection_arn,
         "GitHubWorkflowNameForDeployment": cfg.deploy_workflow,
         "SeedCodeBucketName": vals["data_bucket"]}
    return [{"Key": k, "Value": v} for k, v in p.items()]


def template_provider_name(filename: str) -> str:
    """CfnTemplateProvider.TemplateName must match (?=.{1,32}$)[a-zA-Z0-9](-*[a-zA-Z0-9])*: no underscores or dots."""
    name = re.sub(r"[^A-Za-z0-9]+", "-", filename.rsplit(".", 1)[0]).strip("-")
    return name[:32].rstrip("-")


def _project_stack(cfn, project_id: str) -> Optional[dict]:
    for page in cfn.get_paginator("list_stacks").paginate():
        for st in page["StackSummaries"]:
            if project_id in st["StackName"] and st["StackStatus"] != "DELETE_COMPLETE":
                return st
    return None


def _stack_failures(cfn, stack_id: str, limit: int = 3) -> list:
    out = []
    for e in cfn.describe_stack_events(StackName=stack_id)["StackEvents"]:
        r = e.get("ResourceStatusReason") or ""
        if e["ResourceStatus"].endswith("_FAILED") and "cancelled" not in r and e["LogicalResourceId"] != e["StackName"]:
            out.append(f"{e['LogicalResourceId']} {e['ResourceStatus']}: {r[:300]}")
    return out[:limit]


def _never_created(cfn, stack_id: str) -> set:
    """Logical IDs whose CREATE failed and never succeeded, so retaining them on delete leaves nothing behind."""
    created, failed = set(), set()
    for e in cfn.describe_stack_events(StackName=stack_id)["StackEvents"]:
        if e["ResourceStatus"] == "CREATE_COMPLETE":
            created.add(e["LogicalResourceId"])
        elif e["ResourceStatus"] == "CREATE_FAILED":
            failed.add(e["LogicalResourceId"])
    return failed - created


def remove_failed_project(cfg: LabConfig, session, log=print) -> None:
    """Delete a CreateFailed project and its stack so the project can be created again. Only resources that were
    never created may be skipped during the stack delete; anything else stops with a message."""
    sm, cfn = session.client("sagemaker"), session.client("cloudformation")
    pid = sm.describe_project(ProjectName=cfg.project_name)["ProjectId"]
    st = _project_stack(cfn, pid)
    if st:
        for line in _stack_failures(cfn, st["StackId"]):
            log("  project stack: " + line)
        cfn.delete_stack(StackName=st["StackId"])
        status = _wait_gone(cfn, st["StackId"])
        if status == "DELETE_FAILED":
            stuck = {r["LogicalResourceId"] for r in cfn.describe_stack_resources(StackName=st["StackId"])["StackResources"]
                     if r["ResourceStatus"] == "DELETE_FAILED"}
            if not stuck <= _never_created(cfn, st["StackId"]):
                raise PreflightError(f"Couldn't delete the failed project's stack {st['StackName']}: "
                                     f"{sorted(stuck)} exist and failed to delete. Delete them, then re-run.")
            cfn.delete_stack(StackName=st["StackId"], RetainResources=sorted(stuck))
            status = _wait_gone(cfn, st["StackId"])
        if status not in ("deleted", "DELETE_COMPLETE"):
            raise PreflightError(f"The failed project's stack {st['StackName']} is {status}. See its events, then re-run.")
    sm.delete_project(ProjectName=cfg.project_name)
    end = time.time() + 600
    while time.time() < end and project_status(sm, cfg.project_name) is not None:
        time.sleep(10)
    log("- removed the failed project")


def ensure_project(cfg: LabConfig, session, vals: dict, connection_arn: str, poll: int = 15, log=print) -> str:
    sm = session.client("sagemaker")
    status = project_status(sm, cfg.project_name)
    if status == "CreateFailed":
        log("The project exists from an earlier run but failed to create. Removing it so it can be created again:")
        remove_failed_project(cfg, session, log=log)
        status = None
    if status is None:
        url = f"https://{vals['data_bucket']}.s3.{vals['region']}.amazonaws.com/{cfg.project_template}"
        provider = {"TemplateName": template_provider_name(cfg.project_template), "TemplateURL": url,
                    "Parameters": project_parameters(cfg, vals, connection_arn)}
        if vals.get("launch_role"):
            provider["RoleARN"] = vals["launch_role"]
        try:
            sm.create_project(ProjectName=cfg.project_name,
                              ProjectDescription=f"{cfg.model_name} CI/CD (GitHub Actions)",
                              TemplateProviders=[{"CfnTemplateProvider": provider}])
        except sm.exceptions.ClientError as e:
            if "already exists" not in str(e):
                raise
            raise PreflightError(
                f"The name {cfg.project_name} still belongs to a deleted project (status DeleteCompleted), and "
                "SageMaker won't reuse it yet. Set PROJECT_NAME in the configuration cell to a new name, for example "
                f"{cfg.project_name[:30]}2, restart the kernel and run from the top. "
                + ("The repos stay the same." if cfg.lab == "4c" else
                   "The model name, model package group and repos stay the same.")) from e
        log("+ creating project (2-5 min)...")
    elif status == "CreateCompleted":
        log("= project exists")
    while (status := project_status(sm, cfg.project_name)) in ("Pending", "CreateInProgress"):
        time.sleep(poll)
    if status != "CreateCompleted":
        pid = sm.describe_project(ProjectName=cfg.project_name)["ProjectId"]
        cfn = session.client("cloudformation")
        st = _project_stack(cfn, pid)
        why = "\n  ".join(_stack_failures(cfn, st["StackId"])) if st else "(no stack found)"
        raise PreflightError(f"Project is {status}. First failures in its stack:\n  {why}\n"
                             "Fix the cause, then re-run this cell: it removes the failed project and creates it again.")
    return status


# --------------------------------------------------------------------------- repo configuration
def _repo_path(cfg: LabConfig, repo: str) -> str:
    return os.path.join(cfg.workdir, repo)


_GIT_READY = set()


def sync_repo(cfg: LabConfig, gh: GitHubBackend, repo: str) -> str:
    """Clone or fast-forward the repo. Tolerates a repo with no commits yet (the project's seed push creates main)."""
    if id(gh) not in _GIT_READY:
        gh.prepare_git()                       # gh: credential helper in ~/.gitconfig, no token stored by git
        _GIT_READY.add(id(gh))
    path = _repo_path(cfg, repo)
    if not os.path.isdir(os.path.join(path, ".git")):
        os.makedirs(cfg.workdir, exist_ok=True)
        git(gh, "clone", "--quiet", f"https://github.com/{cfg.github_owner}/{repo}.git", path)
    if git(gh, "ls-remote", "--heads", "origin", cfg.branch, cwd=path).strip():
        git(gh, "fetch", "--quiet", "origin", cwd=path)
        git(gh, "checkout", "--quiet", "-B", cfg.branch, f"origin/{cfg.branch}", cwd=path)
    git(gh, "config", "user.name", gh.login(), cwd=path)
    git(gh, "config", "user.email", f"{gh.user_id()}+{gh.login()}@users.noreply.github.com", cwd=path)
    return path


def wait_for_seed(cfg: LabConfig, gh: GitHubBackend, repo: str, timeout: int = 300, poll: int = 15, log=print) -> str:
    """The project's CodeBuild job pushes the seed code shortly after creation: models/<name>/ in 4A's shared repos,
    the repo root in 4C's (marker: configs/dev-config.json in the build repo, buildspec.yml in the deploy repo)."""
    if cfg.lab == "4c":
        marker = "configs/dev-config.json" if repo == cfg.build_repo else "buildspec.yml"
    else:
        marker = os.path.join("models", cfg.model_name)
    end = time.time() + timeout
    while True:
        path = sync_repo(cfg, gh, repo)
        if os.path.exists(os.path.join(path, marker)):
            return path
        if time.time() > end:
            hint = (" Most likely the AWS Connector app can't see this repository: add it to the app's repository "
                    "access in GitHub, then see the troubleshooting table.") if cfg.lab == "4c" else ""
            raise TimeoutError(f"{marker} has not appeared in {repo}. Check the project's seed-code CodeBuild job "
                               f"(name contains '{cfg.project_name}').{hint}")
        log(f"waiting for seed code in {repo}...")
        time.sleep(poll)


def lift_workflow(path: str, model: str) -> bool:
    """Run the seed's setup_workflow.sh only if the workflow is still inside models/<model>/. Returns True if it ran."""
    mdir = os.path.join(path, "models", model)
    if not (os.path.exists(os.path.join(mdir, "setup_workflow.sh")) and os.path.isdir(os.path.join(mdir, ".github"))):
        return False
    p = subprocess.run(["bash", "setup_workflow.sh"], cwd=mdir, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"setup_workflow.sh failed: {p.stderr[:300]}")
    return True


_CDK_CHECK_OLD = """        STACK_EXISTS=$(aws cloudformation list-stacks \\
          --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE \\
          --query "StackSummaries[?StackName=='CDKToolkit-${CDK_QUALIFIER}'].StackName" \\
          --output text) || true
"""
_CDK_CHECK_NEW = """        # Lab 4A bootstrap notebook: detect the CDK bootstrap by its SSM version parameter, which CDK keys on the
        # qualifier, not by stack name. Workshop Studio provisions the bootstrap as stack cdktoolkit-gitactions
        # (lowercased), so a check for CDKToolkit-gitactions misses it and tries to bootstrap again.
        STACK_EXISTS=$(aws ssm get-parameter --name "/cdk-bootstrap/${CDK_QUALIFIER}/version" \\
          --query Parameter.Value --output text 2>/dev/null) || true
"""


def patch_deploy_workflow(path: str, log=print) -> bool:
    """Make deploy.yml detect the CDK bootstrap by its SSM parameter. Returns True if the file changed.
    TODO: drop once the seed code's deploy.yml makes the same change."""
    wf = os.path.join(path, ".github", "workflows", "deploy.yml")
    if not os.path.exists(wf):
        return False
    text = open(wf).read()
    if _CDK_CHECK_NEW in text:
        return False
    if _CDK_CHECK_OLD not in text:
        log("! deploy.yml's CDK bootstrap check isn't the expected one; leaving it unchanged")
        return False
    open(wf, "w").write(text.replace(_CDK_CHECK_OLD, _CDK_CHECK_NEW))
    return True


def configure_build_repo(cfg: LabConfig, gh: GitHubBackend, vals: dict, log=print) -> bool:
    """One commit: config values + workflow moved to the repo root. The push starts the training pipeline."""
    path = wait_for_seed(cfg, gh, cfg.build_repo, log=log)
    f = os.path.join(path, cfg.build_config)
    cur = json.load(open(f))
    if cur.get("model_package_group_name") != cfg.model_package_group:
        raise RuntimeError(f"{cfg.build_config}: model_package_group_name is {cur.get('model_package_group_name')!r}, "
                           f"expected {cfg.model_package_group!r}")
    patch_json(f, {"aws_region": vals["region"], "DataBucketName": vals["data_bucket"],
                   "sagemaker_pipeline_role_arn": vals["pipeline_role"], "sagemaker_project_name": cfg.project_name,
                   "mlflow_tracking_uri": vals["mlflow_arn"]})
    lift_workflow(path, cfg.model_name)
    return commit_push(gh, path, f"Configure pipeline for {cfg.model_name}", log=log)


def configure_deploy_repo(cfg: LabConfig, gh: GitHubBackend, vals: dict, log=print) -> bool:
    """Two pushes. deploy.yml triggers on deploy_config.json changes, so the config goes in first, before the
    workflow exists at the repo root. Otherwise it would run with no approved model and fail."""
    path = wait_for_seed(cfg, gh, cfg.deploy_repo, log=log)
    f = os.path.join(path, cfg.deploy_config)
    cur = json.load(open(f))
    if cur.get("model_package_group_name") != cfg.model_package_group:
        raise RuntimeError(f"{cfg.deploy_config}: model_package_group_name is {cur.get('model_package_group_name')!r}")
    ep = {**cur.get("endpoint_config", {}), "instance_type": cfg.deploy_instance}
    patch_json(f, {"aws_region": vals["region"], "deploy_account": vals["account"], "DataBucketName": vals["data_bucket"],
                   "project_name": vals["workshop_project"], "enable_inference_capture": True, "endpoint_config": ep})
    changed = commit_push(gh, path, f"Configure deployment for {cfg.model_name}", log=log, paths=[cfg.deploy_config])
    lifted = lift_workflow(path, cfg.model_name)
    patched = patch_deploy_workflow(path, log=log)
    if lifted or patched:
        msg = "Move deploy workflow to repository root" if lifted else "Detect the CDK bootstrap by its SSM parameter"
        changed = commit_push(gh, path, msg, log=log) or changed
    return changed


# --------------------------------------------------------------------------- live status
def _project_pipelines(cfg: LabConfig, sm) -> list:
    """Pipelines whose name starts with the project name, newest first. ListPipelines rejects SortBy=CreationTime
    together with PipelineNamePrefix, so sort here."""
    pipes = []
    for page in sm.get_paginator("list_pipelines").paginate(PipelineNamePrefix=cfg.project_name):
        pipes += page["PipelineSummaries"]
    return sorted(pipes, key=lambda p: p.get("CreationTime") or 0, reverse=True)


def _pipeline_status(cfg: LabConfig, sm) -> Optional[str]:
    for p in _project_pipelines(cfg, sm)[:1]:
        ex = sm.list_pipeline_executions(PipelineName=p["PipelineName"], MaxResults=1)["PipelineExecutionSummaries"]
        if ex:
            return f"{p['PipelineName']}: {ex[0]['PipelineExecutionStatus']}"
    return None


def _model_packages(cfg: LabConfig, sm) -> list:
    try:
        return sm.list_model_packages(ModelPackageGroupName=cfg.model_package_group, SortBy="CreationTime",
                                      SortOrder="Descending")["ModelPackageSummaryList"]
    except Exception:                                                           # noqa: BLE001
        return []


def watch_build(cfg: LabConfig, gh: GitHubBackend, sm, minutes: int = 40, poll: int = 30, log=print) -> bool:
    """Print the GitHub Actions run and SageMaker pipeline status whenever either changes. Returns True when a model
    package is waiting for approval. Safe to stop and re-run at any time."""
    last, shown, end = None, None, time.time() + minutes * 60
    while time.time() < end:
        run = gh.latest_run(cfg.github_owner, cfg.build_repo)
        pkgs = _model_packages(cfg, sm)
        line = (f"Actions: {(run['status'] + '/' + str(run['conclusion'])) if run else 'no run yet'} | "
                f"Pipeline: {_pipeline_status(cfg, sm) or 'not started'} | "
                f"Model packages: {', '.join(m['ModelApprovalStatus'] for m in pkgs[:3]) or 'none'}")
        if line != last:
            new_run = run and run["url"] != shown
            log(time.strftime("%H:%M:%S ") + line + (f"\n   {run['url']}" if new_run else ""))
            shown = run["url"] if run else shown
            last = line
        if any(m["ModelApprovalStatus"] == "PendingManualApproval" for m in pkgs):
            log(f"A model in {cfg.model_package_group} is waiting for your approval. Continue with the lab text.")
            return True
        if (run and run["status"] == "completed" and run["conclusion"] == "success" and pkgs
                and (_pipeline_status(cfg, sm) or "").endswith("Succeeded")):
            log(f"Nothing new to build: the latest build succeeded and the newest model in {cfg.model_package_group} "
                f"is {pkgs[0]['ModelApprovalStatus']}. A new version appears only after a change to the build repo.")
            return True
        if run and run["status"] == "completed" and run["conclusion"] not in ("success", None, ""):
            log(f"The build workflow ended with {run['conclusion']}. Open the run link above for the failing step.")
            return False
        time.sleep(poll)
    log("Still running. Re-run this cell to keep watching.")
    return False


CDK_TOOLKIT_STACK = "CDKToolkit-gitactions"          # deploy.yml bootstraps CDK with qualifier "gitactions"


def watch_deploy(cfg: LabConfig, gh: GitHubBackend, sm, minutes: int = 30, poll: int = 30, log=print,
                 cfn_client=None) -> bool:
    """After approval: print the deploy workflow and endpoint status until the endpoint is InService."""
    last, shown, end = None, None, time.time() + minutes * 60
    while time.time() < end:
        run = gh.latest_run(cfg.github_owner, cfg.deploy_repo)
        try:
            ep = sm.describe_endpoint(EndpointName=cfg.endpoint_name)["EndpointStatus"]
        except Exception:                                                       # noqa: BLE001
            ep = "not created yet"
        pkgs = _model_packages(cfg, sm)
        newest = pkgs[0]["ModelApprovalStatus"] if pkgs else "no model yet"
        line = (f"Newest model: {newest} | Deploy workflow: "
                f"{(run['status'] + '/' + str(run['conclusion'])) if run else 'no run yet'} | Endpoint {cfg.endpoint_name}: {ep}")
        if newest == "PendingManualApproval" and not run and line != last:
            log("The newest model is waiting for your approval. The deploy starts after you approve it in Studio: "
                f"Models > Registered models > {cfg.model_package_group} > newest version > Update status > Approved.")
        if line != last:
            new_run = run and run["url"] != shown
            log(time.strftime("%H:%M:%S ") + line + (f"\n   {run['url']}" if new_run else ""))
            shown = run["url"] if run else shown
            last = line
        if ep == "InService":
            log("Endpoint is InService.")
            return True
        if ep == "Failed" or (run and run["status"] == "completed" and run["conclusion"] not in ("success", None, "")):
            log(f"The deploy failed. Open the run link ({run['url'] if run else 'see the Actions tab'}) for the failing step.")
            if cfn_client is not None:
                for name in (CDK_TOOLKIT_STACK, cfg.endpoint_stack):
                    st = stack_status(cfn_client, name)
                    if st and (st["StackStatus"].endswith("_FAILED") or "ROLLBACK" in st["StackStatus"]):
                        log(f"  stack {name} is {st['StackStatus']}:")
                        for line in _stack_failures(cfn_client, st["StackId"]):
                            log("    " + line)
            return False
        time.sleep(poll)
    log("Still deploying. Re-run this cell to keep watching.")
    return False


# --------------------------------------------------------------------------- one-call preflight
def preflight(cfg: LabConfig, session, gh: GitHubBackend, log=print) -> dict:
    """Read-only. Returns the discovered AWS values, or raises PreflightError with every problem listed."""
    vals = discover_aws_values(cfg, session)
    iam, cfn = session.client("iam"), session.client("cloudformation")
    checks = (check_github(cfg, gh)
              + [check_boto3_supports_template_projects(session),
                 check_oidc_provider(cfg, iam, cfn),
                 check_oidc_role_creatable(cfg, vals, iam, cfn)]
              + check_tables(cfg, session, vals["data_bucket"])
              + check_aws_values(vals))
    for k in ("account", "region", "data_bucket", "pipeline_role", "mlflow_arn"):
        log(f"  {k:14} {vals.get(k)}")
    log(f"  {'environment':14} {'Workshop Studio event' if vals['is_event'] else 'own account'}"
        f"; OIDC stack: {oidc_stack_plan(cfg, cfn, vals)}")
    report(checks, log=log)
    log("Preflight passed. Nothing has been created yet.")
    return vals


# =========================================================================== Lab 4C (CodePipeline flavour)
# Lab 4C's template (S3_model_build_deploy_template.yaml) builds and deploys with CodePipeline/CodeBuild through the
# CodeConnection. No IAM roles are created, so the whole setup runs as the Studio role. Resource names come from the
# template: pipelines sagemaker-<project>-<id>-modelbuild / -modeldeploy, SageMaker pipeline and model package group
# <project>-<id>, endpoint <project>-<id> (truncated to 63 chars by deploy_with_fallback.py).
LAB4C_CONFIG_FILE = "configs/dev-config.json"


def lab4c_names(cfg: LabConfig, sm) -> dict:
    pid = sm.describe_project(ProjectName=cfg.project_name)["ProjectId"]
    stem = f"{cfg.project_name}-{pid}"
    return {"project_id": pid, "build_pipeline": f"sagemaker-{stem}-modelbuild",
            "deploy_pipeline": f"sagemaker-{stem}-modeldeploy", "sm_pipeline": stem, "model_group": stem,
            "endpoint": stem[:63].rstrip("-")}


def check_connector_access(cfg: LabConfig, gh: GitHubBackend) -> Check:
    """Lab 4C reuses Lab 4A's connection. If the AWS Connector app was installed with 'Only select repositories',
    the 4C repos must be added to it, or the project's seed check-in can't push to them (and the project would have
    to be deleted and recreated under a new name)."""
    name = "AWS Connector app can reach the 4C repos"
    if gh.owner_type(cfg.github_owner) != "Organization":
        return Check(name, True, detail="can't check on a personal account; make sure the app includes both 4C repos")
    try:
        inst = [i for i in gh.get_json(f"/orgs/{cfg.github_owner}/installations")["installations"]
                if "aws-connector" in (i.get("app_slug") or "")]
    except Exception as e:                                                      # noqa: BLE001
        return Check(name, True, detail=f"can't list the org's app installations ({str(e)[:80]}); check by hand")
    if not inst:
        return Check(name, False, "The AWS Connector app isn't installed on this organization. Finish Lab 4A's "
                     "connection step first (or install the app on this organization).")
    if inst[0].get("repository_selection") == "all" or cfg.connector_has_repos:
        return Check(name, True, detail=inst[0].get("repository_selection"))
    return Check(name, False,
                 f"The app has access to selected repositories only. Run section 3 (repositories) first, then open "
                 f"https://github.com/organizations/{cfg.github_owner}/settings/installations, choose Configure next to "
                 f"the AWS Connector app, add {cfg.build_repo} and {cfg.deploy_repo}, and choose Save. Then set "
                 "CONNECTOR_HAS_4C_REPOS = True in section 0 and run from the top.")


def check_4c_repos_empty(cfg: LabConfig, gh: GitHubBackend, session) -> Check:
    """Before the project exists, both 4C repos must have no commits (see ensure_repos)."""
    name = "4C repos are empty, ready for the seed code"
    if project_status(session.client("sagemaker"), cfg.project_name) == "CreateCompleted":
        return Check(name, True, detail="project already created")
    full = [r for r in (cfg.build_repo, cfg.deploy_repo) if not gh.repo_is_empty(cfg.github_owner, r)]
    if not full:
        return Check(name, True)
    return Check(name, False,
                 f"{', '.join(full)} already {'has' if len(full) == 1 else 'have'} commits, so the project's seed "
                 "check-in would be rejected. Delete the repo(s) on github.com (Settings > General > Delete this "
                 "repository) and run this cell again: it recreates them empty. Then add the new repos to the AWS "
                 "Connector app (section 4): GitHub treats a recreated repo as a new one.")


def preflight_4c(cfg: LabConfig, session, gh: GitHubBackend, log=print) -> dict:
    """Read-only. Lab 4C needs no Lab 2 tables and no OIDC role."""
    vals = discover_aws_values(cfg, session)
    checks = (check_github(cfg, gh)
              + [check_boto3_supports_template_projects(session)]
              + check_aws_values(vals))
    for k in ("account", "region", "data_bucket", "pipeline_role", "mlflow_arn"):
        log(f"  {k:14} {vals.get(k)}")
    report(checks, log=log)
    log("Preflight passed. Nothing has been created yet.")
    return vals


def configure_4c_build_repo(cfg: LabConfig, gh: GitHubBackend, vals: dict, log=print) -> bool:
    """Fill in configs/dev-config.json (the values the Lab 4C page had participants copy by hand) and push. The push
    starts the model-build CodePipeline. The deploy repo needs no change."""
    wait_for_seed(cfg, gh, cfg.deploy_repo, log=log)
    path = wait_for_seed(cfg, gh, cfg.build_repo, log=log)
    patch_json(os.path.join(path, LAB4C_CONFIG_FILE),
               {"AWS_REGION": vals["region"], "SAGEMAKER_ROLE": vals["pipeline_role"],
                "S3_BUCKET": vals["data_bucket"], "MLFLOW_TRACKING_ARN": vals["mlflow_arn"]})
    return commit_push(gh, path, "Configure the fine-tuning pipeline", log=log, paths=[LAB4C_CONFIG_FILE])


def _head_sha(cfg: LabConfig, repo: str) -> Optional[str]:
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_repo_path(cfg, repo), capture_output=True, text=True)
    return p.stdout.strip() or None


def _pipeline_executions(cp, name: str) -> list:
    try:
        return cp.list_pipeline_executions(pipelineName=name, maxResults=10)["pipelineExecutionSummaries"]
    except Exception:                                                           # noqa: BLE001
        return []


def _failed_action(cp, name: str) -> str:
    for stage in cp.get_pipeline_state(name=name).get("stageStates", []):
        for a in stage.get("actionStates", []):
            ex = a.get("latestExecution") or {}
            if ex.get("status") == "Failed":
                return f"{stage['stageName']}/{a['actionName']}: {(ex.get('errorDetails') or {}).get('message', '')[:300]}"
    return ""


def watch_4c_build(cfg: LabConfig, session, minutes: int = 60, poll: int = 30, log=print) -> bool:
    """Follow the model-build CodePipeline run for your config commit, then the SageMaker pipeline, until a model is
    waiting for approval. The project's own seed commit starts an earlier run that fails on placeholder values; that
    run is expected and ignored. Safe to stop and re-run."""
    sm, cp = session.client("sagemaker"), session.client("codepipeline")
    n = lab4c_names(cfg, sm)
    sha = _head_sha(cfg, cfg.build_repo)
    last, end = None, time.time() + minutes * 60
    while time.time() < end:
        execs = _pipeline_executions(cp, n["build_pipeline"])
        mine = next((e for e in execs if any(r.get("revisionId") == sha for r in e.get("sourceRevisions", []))), None)
        sm_ex = []
        try:
            sm_ex = sm.list_pipeline_executions(PipelineName=n["sm_pipeline"], MaxResults=1)["PipelineExecutionSummaries"]
        except Exception:                                                       # noqa: BLE001
            pass
        pkgs = []
        try:
            pkgs = sm.list_model_packages(ModelPackageGroupName=n["model_group"], SortBy="CreationTime",
                                          SortOrder="Descending")["ModelPackageSummaryList"]
        except Exception:                                                       # noqa: BLE001
            pass
        line = (f"CodePipeline (your commit): {mine['status'] if mine else 'not started yet'} | "
                f"SageMaker pipeline: {sm_ex[0]['PipelineExecutionStatus'] if sm_ex else 'not started'} | "
                f"Model packages: {', '.join(m['ModelApprovalStatus'] for m in pkgs[:3]) or 'none'}")
        if line != last:
            log(time.strftime("%H:%M:%S ") + line)
            last = line
        if any(m["ModelApprovalStatus"] == "PendingManualApproval" for m in pkgs):
            log(f"A model in {n['model_group']} is waiting for your approval. Continue with the lab text.")
            return True
        if pkgs and sm_ex and sm_ex[0]["PipelineExecutionStatus"] == "Succeeded" and (not mine or mine["status"] == "Succeeded"):
            log(f"Nothing new to build: the newest model in {n['model_group']} is {pkgs[0]['ModelApprovalStatus']}.")
            return True
        if mine and mine["status"] in ("Failed", "Stopped"):
            log(f"The model-build pipeline failed: {_failed_action(cp, n['build_pipeline'])}")
            return False
        if sm_ex and sm_ex[0]["PipelineExecutionStatus"] in ("Failed", "Stopped") and mine and mine["status"] == "Succeeded":
            d = sm.describe_pipeline_execution(PipelineExecutionArn=sm_ex[0]["PipelineExecutionArn"])
            log(f"The SageMaker pipeline {sm_ex[0]['PipelineExecutionStatus'].lower()}: "
                f"{d.get('FailureReason', '')[:300]} If the newest execution was a GPU capacity retry, keep watching.")
        time.sleep(poll)
    log("Still running. Re-run this cell to keep watching.")
    return False


def watch_4c_deploy(cfg: LabConfig, session, minutes: int = 40, poll: int = 30, log=print) -> bool:
    """After approval: follow the model-deploy CodePipeline and the endpoint until it is InService."""
    sm, cp = session.client("sagemaker"), session.client("codepipeline")
    n = lab4c_names(cfg, sm)
    last, end = None, time.time() + minutes * 60
    while time.time() < end:
        execs = _pipeline_executions(cp, n["deploy_pipeline"])
        try:
            ep = sm.describe_endpoint(EndpointName=n["endpoint"])
            ep_status, ep_type = ep["EndpointStatus"], ""
            cfgs = sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])["ProductionVariants"]
            ep_type = f" on {cfgs[0].get('InstanceType')}" if cfgs else ""
        except Exception:                                                       # noqa: BLE001
            ep_status, ep_type = "not created yet", ""
        line = (f"Deploy pipeline: {execs[0]['status'] if execs else 'no run yet'} | "
                f"Endpoint {n['endpoint']}: {ep_status}{ep_type}")
        if line != last:
            log(time.strftime("%H:%M:%S ") + line)
            last = line
        if ep_status == "InService" and execs and execs[0]["status"] == "Succeeded":
            log("Endpoint is InService.")
            return True
        if execs and execs[0]["status"] in ("Failed", "Stopped"):
            log(f"The deploy pipeline failed: {_failed_action(cp, n['deploy_pipeline'])}")
            return False
        time.sleep(poll)
    log("Still deploying. Re-run this cell to keep watching.")
    return False


def cleanup_4c(cfg: LabConfig, gh: GitHubBackend, session, confirm: bool = False, delete_repos: bool = False,
               log=print) -> None:
    """Dry run unless confirm=True. Deletes the endpoint (with its endpoint configs and models) and the project.
    The CodeConnection is shared with Lab 4A and is kept."""
    sm = session.client("sagemaker")
    n = lab4c_names(cfg, sm) if project_status(sm, cfg.project_name) else None
    plan = ([f"endpoint {n['endpoint']} (GPU, the main cost)"] if n else []) + [f"project {cfg.project_name}"]
    if delete_repos:
        plan += [f"GitHub repo {cfg.github_owner}/{r}" for r in (cfg.build_repo, cfg.deploy_repo)]
    if not confirm:
        log("Dry run. Would delete:\n - " + "\n - ".join(plan) + "\nSet CONFIRM = True and re-run to delete.")
        return
    if n:
        try:
            ep = sm.describe_endpoint(EndpointName=n["endpoint"])
            models = [v["ModelName"] for v in sm.describe_endpoint_config(
                EndpointConfigName=ep["EndpointConfigName"])["ProductionVariants"]]
            sm.delete_endpoint(EndpointName=n["endpoint"])
            sm.delete_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
            for m in models:
                sm.delete_model(ModelName=m)
            log(f"endpoint {n['endpoint']}: deleted, with its endpoint config and {len(models)} model(s)")
        except Exception as e:                                                  # noqa: BLE001
            log(f"endpoint {n['endpoint']}: {'already gone' if 'Could not find' in str(e) else 'NOT deleted (' + str(e)[:150] + ')'}")
        try:
            sm.delete_project(ProjectName=cfg.project_name)
            end = time.time() + 1200
            while time.time() < end and project_status(sm, cfg.project_name) not in (None, "DeleteFailed"):
                time.sleep(15)
            log(f"project {cfg.project_name}: {'deleted' if project_status(sm, cfg.project_name) is None else 'DeleteFailed'}")
        except Exception as e:                                                  # noqa: BLE001
            log(f"project {cfg.project_name}: NOT deleted ({str(e)[:150]})")
    if delete_repos:
        for r in (cfg.build_repo, cfg.deploy_repo):
            ok = gh.delete_repo(cfg.github_owner, r)
            log(f"repo {r}: {'deleted' if ok else 'NOT deleted (needs the delete_repo scope, or delete it on github.com)'}")
    log(f"The connection {cfg.connection_name} is shared with Lab 4A and was kept.")
