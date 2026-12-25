$ErrorActionPreference = "Stop"

$projectDirectory = $PSScriptRoot
$pythonExecutable = Join-Path $projectDirectory "venv\Scripts\python.exe"
$pipelineScript = Join-Path $projectDirectory "rag_pipeline_improved.py"
$questionsFile = Join-Path $projectDirectory "evaluation_questions_pilot.csv"
$logDirectory = Join-Path $projectDirectory "experiment_logs"

foreach ($requiredFile in @($pythonExecutable, $pipelineScript, $questionsFile)) {
    if (-not (Test-Path -LiteralPath $requiredFile)) {
        throw "Required file was not found: $requiredFile"
    }
}

New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$transcriptPath = Join-Path $logDirectory "threshold_suite_$timestamp.txt"

Set-Location -LiteralPath $projectDirectory
Start-Transcript -LiteralPath $transcriptPath | Out-Null

try {
    $commonArguments = @(
        ".\rag_pipeline_improved.py",
        "--sample-mode", "first",
        "--max-source-docs", "1000",
        "--chunk-size", "180",
        "--chunk-overlap", "40",
        "--top-k", "1",
        "--reuse-index",
        "--max-new-tokens", "30",
        "--questions-file", ".\evaluation_questions_pilot.csv"
    )

    foreach ($threshold in @(0.45, 0.50, 0.55, 0.65)) {
        Write-Host ""
        Write-Host "============================================================"
        Write-Host "RUNNING EXPERIMENT: Distance threshold = $threshold"
        Write-Host "============================================================"
        & $pythonExecutable @commonArguments "--distance-threshold" "$threshold"
        if ($LASTEXITCODE -ne 0) {
            throw "Experiment threshold=$threshold failed with exit code $LASTEXITCODE"
        }
    }
}
finally {
    Stop-Transcript | Out-Null
}

Write-Host ""
Write-Host "The distance-threshold experiment suite has completed."
Write-Host "Result files: $logDirectory"
Write-Host "Full transcript: $transcriptPath"
