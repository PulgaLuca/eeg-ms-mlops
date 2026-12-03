param(
    [string]$PythonExe = ".\.venv\Scripts\python.exe",
    [string]$ConfigPattern = "screen_*.yaml"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ConfigDirectory = Join-Path $ProjectRoot "configs\experiments"
$LogDirectory = Join-Path $ProjectRoot "artifacts\runs\screening_batch_logs"
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$TranscriptPath = Join-Path $LogDirectory "experiment_batch_$Timestamp.log"
$SummaryPath = Join-Path $LogDirectory "experiment_batch_$Timestamp.csv"
$PythonPath = if ([System.IO.Path]::IsPathRooted($PythonExe)) {
    $PythonExe
} else {
    Join-Path $ProjectRoot $PythonExe
}

if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "Python non trovato: $PythonPath. Specificare il percorso con -PythonExe."
}

$Configurations = @(Get-ChildItem -LiteralPath $ConfigDirectory -Filter $ConfigPattern -File | Sort-Object Name)
if ($Configurations.Count -eq 0) {
    throw "Nessuna configurazione corrisponde a '$ConfigPattern' in $ConfigDirectory"
}

New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
$Results = [System.Collections.Generic.List[object]]::new()
Set-Location -LiteralPath $ProjectRoot
Start-Transcript -LiteralPath $TranscriptPath | Out-Null

try {
    Write-Host "Avvio batch: $($Configurations.Count) configurazioni ($ConfigPattern)"
    foreach ($Configuration in $Configurations) {
        $Started = Get-Date
        Write-Host "`n[$($Results.Count + 1)/$($Configurations.Count)] $($Configuration.Name)"
        & $PythonPath -m eeg_ms.pipeline --config $Configuration.FullName
        $ExitCode = $LASTEXITCODE
        $Finished = Get-Date
        $Status = if ($ExitCode -eq 0) { "completed" } else { "failed" }
        $RunId = ""
        $RecentRuns = Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "artifacts\runs") -Directory -Filter "run_*" -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTimeUtc -Descending
        foreach ($RecentRun in $RecentRuns) {
            $MetadataPath = Join-Path $RecentRun.FullName "metadata.json"
            if (-not (Test-Path -LiteralPath $MetadataPath -PathType Leaf)) { continue }
            try {
                $RunMetadata = Get-Content -LiteralPath $MetadataPath -Raw | ConvertFrom-Json
                if ($RunMetadata.configuration.name -eq $Configuration.BaseName -and
                    $RecentRun.CreationTimeUtc -ge $Started.ToUniversalTime().AddSeconds(-2)) {
                    $RunId = $RecentRun.Name
                    break
                }
            } catch {
                continue
            }
        }
        $Results.Add([PSCustomObject]@{
            configuration = $Configuration.Name
            run_id = $RunId
            status = $Status
            exit_code = $ExitCode
            started_at = $Started.ToString("o")
            duration_seconds = [Math]::Round(($Finished - $Started).TotalSeconds, 1)
        })
        $Results | Export-Csv -LiteralPath $SummaryPath -NoTypeInformation -Encoding utf8
        if ($ExitCode -ne 0) {
            Write-Warning "Run fallito ($ExitCode): $($Configuration.Name). Continuo con il successivo."
        }
    }
} finally {
    Stop-Transcript | Out-Null
}

Write-Host "`nRiepilogo: $SummaryPath"
Write-Host "Log completo: $TranscriptPath"
$Results | Format-Table -AutoSize
if (($Results | Where-Object status -eq "failed").Count -gt 0) {
    exit 1
}
