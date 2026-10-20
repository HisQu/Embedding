# Evaluation tooling only; excluded from the installed embedding package.
param([Parameter(Mandatory=$true)][string]$Root)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath $Root).Path.TrimEnd('\')
$expectedRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../.local/embedding-eval')).TrimEnd('\')
if (-not $taskRoot.Equals($expectedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Cleanup is restricted to the workspace .local/embedding-eval directory.'
}
$delivery = Get-Content -LiteralPath (Join-Path $taskRoot 'deliverable/provenance.json') -Raw | ConvertFrom-Json
$manifest = Get-Content -LiteralPath (Join-Path $taskRoot 'deliverable/rg.manifest.json') -Raw | ConvertFrom-Json
$review = Get-Content -LiteralPath (Join-Path $taskRoot 'review/counts.json') -Raw | ConvertFrom-Json
$verification = Get-Content -LiteralPath (Join-Path $taskRoot 'phase2/verification.json') -Raw | ConvertFrom-Json
if ($manifest.document_count -ne 72696 -or $review.queries -ne 10 -or $delivery.vector_cosine_min -lt 0.99 -or @($verification.models.PSObject.Properties).Count -lt 5) {
    throw 'Final index, review and verification must pass before cleanup.'
}
$keepFolder = 'models--' + $delivery.model.Replace('/', '--')

function LogicalBytes([string]$TaskPath) {
    if (-not (Test-Path -LiteralPath $TaskPath)) { return [long]0 }
    $item = Get-Item -LiteralPath $TaskPath -Force
    if (-not $item.PSIsContainer) { return [long]$item.Length }
    return [long](Get-ChildItem -LiteralPath $TaskPath -File -Recurse -Force | Measure-Object -Property Length -Sum).Sum
}

# Retain licence/configuration evidence before removing any non-selected weights.
$runDirectories = Get-ChildItem -LiteralPath (Join-Path $taskRoot 'phase2/runs') -Directory
foreach ($run in $runDirectories) {
    $runFile = Join-Path $run.FullName 'run.json'
    if (-not (Test-Path -LiteralPath $runFile)) { continue }
    $record = Get-Content -LiteralPath $runFile -Raw | ConvertFrom-Json
    $snapshot = Join-Path $taskRoot ('hf/hub/models--' + $record.model.Replace('/', '--') + '/snapshots/' + $record.revision)
    $cardDirectory = Join-Path $taskRoot ('phase2/model-cards/' + $run.Name)
    New-Item -ItemType Directory -Path $cardDirectory -Force | Out-Null
    foreach ($file in (Get-ChildItem -LiteralPath $snapshot -File)) {
        if ($file.Name -in @('README.md','config.json','modules.json','sentence_bert_config.json','config_sentence_transformers.json') -or $file.Name -like '*LICENSE*') {
            Copy-Item -LiteralPath $file.FullName -Destination $cardDirectory -Force
        }
    }
}

$targets = [System.Collections.Generic.List[string]]::new()
foreach ($relative in @('data','expert','runs','research','uv-cache','hf/xet','phase2/data/rows.json','phase2/review-preview.html')) {
    $candidate = Join-Path $taskRoot $relative
    if (Test-Path -LiteralPath $candidate) { $targets.Add($candidate) }
}
foreach ($modelDirectory in (Get-ChildItem -LiteralPath (Join-Path $taskRoot 'hf/hub') -Directory -Filter 'models--*')) {
    if ($modelDirectory.Name -eq $keepFolder) { continue }
    $targets.Add($modelDirectory.FullName)
    $lockDirectory = Join-Path $taskRoot ('hf/hub/.locks/' + $modelDirectory.Name)
    if (Test-Path -LiteralPath $lockDirectory) { $targets.Add($lockDirectory) }
}
foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $taskRoot 'phase2/runs') -Recurse -File)) {
    if ($file.Name -like '*-vectors.npy' -or $file.Name -like '*-queries.npy' -or $file.Name -like '*-matrix.npz' -or $file.Name -like '*-vectorizer.joblib') {
        $targets.Add($file.FullName)
    }
}
$before = LogicalBytes $taskRoot
$removed = @()
foreach ($candidate in $targets) {
    $absolute = [System.IO.Path]::GetFullPath($candidate)
    if (-not $absolute.StartsWith($taskRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Cleanup target escapes the intended directory: $absolute"
    }
    $bytes = LogicalBytes $absolute
    Remove-Item -LiteralPath $absolute -Recurse -Force
    $removed += [pscustomobject]@{path=$absolute; logical_bytes=$bytes}
}
$reclaimed = [long]($removed | Measure-Object -Property logical_bytes -Sum).Sum
$result = [ordered]@{
    logical_bytes_before=$before
    logical_bytes_removed=$reclaimed
    logical_bytes_retained=(LogicalBytes $taskRoot)
    accounting='Logical file sizes; hardlinks and compression mean physical allocation may differ.'
    retained_model=$delivery.model
    retained_runtime='.venv is required for local index queries and planned rebuilds.'
    retained_evidence='Conversion, frozen benchmark IDs/controls, metrics, ranks, model cards, review and package FAISS/lexical deliverable.'
    owned_containers_created=0
    removed=$removed
}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $taskRoot 'phase2/cleanup.json') -Encoding UTF8
Write-Output ('Removed {0:N3} GiB logical; retained {1:N3} GiB.' -f ($reclaimed / 1GB), ($result.logical_bytes_retained / 1GB))
