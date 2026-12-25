$ErrorActionPreference = "Stop"

$projectDirectory = $PSScriptRoot
$pythonExecutable = Join-Path $projectDirectory "venv\Scripts\python.exe"
$pipelineScript = Join-Path $projectDirectory "rag_pipeline_improved.py"
$questionsFile = Join-Path $projectDirectory "evaluation_questions_final.csv"
$logDirectory = Join-Path $projectDirectory "experiment_logs"

foreach ($requiredFile in @($pythonExecutable, $pipelineScript, $questionsFile)) {
    if (-not (Test-Path -LiteralPath $requiredFile)) {
        throw "Required file was not found: $requiredFile"
    }
}

New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$transcriptPath = Join-Path $logDirectory "hard_grounding_evaluation_$timestamp.txt"

Set-Location -LiteralPath $projectDirectory
Start-Transcript -LiteralPath $transcriptPath | Out-Null

try {
    & $pythonExecutable ".\rag_pipeline_improved.py" `
        "--sample-mode" "first" `
        "--max-source-docs" "1000" `
        "--chunk-size" "180" `
        "--chunk-overlap" "40" `
        "--top-k" "1" `
        "--distance-threshold" "0.50" `
        "--reuse-index" `
        "--max-new-tokens" "30" `
        "--questions-file" ".\evaluation_questions_final.csv"

    if ($LASTEXITCODE -ne 0) {
        throw "Hard-grounding evaluation failed with exit code $LASTEXITCODE"
    }
}
finally {
    Stop-Transcript | Out-Null
}

Write-Host ""
Write-Host "The hard-grounding evaluation has completed."
Write-Host "Result files: $logDirectory"
Write-Host "Full transcript: $transcriptPath"
