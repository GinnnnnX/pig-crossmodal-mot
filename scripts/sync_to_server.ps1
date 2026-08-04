param(
    [string]$HostName = "pig-gpu",
    [string]$RemoteRoot = "/home/pig/projects/pig-crossmodal-mot",
    [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path
if ($RemoteRoot -notmatch '^/[A-Za-z0-9._/-]+$') {
    throw "RemoteRoot must be an absolute Linux path containing only safe path characters."
}
if ($Branch -notmatch '^[A-Za-z0-9._/-]+$') {
    throw "Branch contains unsupported characters."
}
Push-Location $repoRoot
try {
    $status = git status --porcelain
    if ($status) {
        throw "Commit or stash local changes before synchronizing. Git bundle sync transfers committed history only."
    }

    $bundle = Join-Path $env:TEMP ("pig-crossmodal-mot-" + [guid]::NewGuid().ToString() + ".bundle")
    git bundle create $bundle --branches
    scp $bundle "${HostName}:/tmp/pig-crossmodal-mot.bundle"

    $remoteTemplate = @'
set -e
REMOTE_ROOT='__REMOTE_ROOT__'
BRANCH='__BRANCH__'
if [ ! -d "$REMOTE_ROOT/.git" ]; then
  mkdir -p "$(dirname "$REMOTE_ROOT")"
  git clone --branch "$BRANCH" /tmp/pig-crossmodal-mot.bundle "$REMOTE_ROOT"
else
  cd "$REMOTE_ROOT"
  test -z "$(git status --porcelain)" || { echo 'Remote worktree is dirty; refusing to overwrite it.' >&2; exit 2; }
  git fetch /tmp/pig-crossmodal-mot.bundle "$BRANCH"
  git checkout -B "$BRANCH" FETCH_HEAD
fi
git -C "$REMOTE_ROOT" remote remove origin 2>/dev/null || true
rm -f /tmp/pig-crossmodal-mot.bundle
'@
    $remoteCommand = $remoteTemplate.Replace('__REMOTE_ROOT__', $RemoteRoot).Replace('__BRANCH__', $Branch)
    $remoteCommand | ssh $HostName "bash -s"
}
finally {
    Pop-Location
}
