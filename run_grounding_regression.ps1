$ErrorActionPreference = "Stop"

$projectDirectory = $PSScriptRoot
$pythonExecutable = Join-Path $projectDirectory "venv\Scripts\python.exe"
$pipelineScript = Join-Path $projectDirectory "rag_pipeline_improved.py"
$questionsFile = Join-Path $projectDirectory "evaluation_questions_grounding_regression.csv"
$logDirectory = Join-Path $projectDirectory "experiment_logs"

foreach ($requiredFile in @($pythonExecutable, $pipelineScript, $questionsFile)) {
    if (-not (Test-Path -LiteralPath $requiredFile)) {
        throw "Required file was not found: $requiredFile"
    }
}

Set-Location -LiteralPath $projectDirectory

& $pythonExecutable ".\rag_pipeline_improved.py" `
    "--sample-mode" "first" `
    "--max-source-docs" "1000" `
    "--chunk-size" "180" `
    "--chunk-overlap" "40" `
    "--top-k" "1" `
    "--distance-threshold" "0.50" `
    "--reuse-index" `
    "--max-new-tokens" "30" `
    "--questions-file" ".\evaluation_questions_grounding_regression.csv"

if ($LASTEXITCODE -ne 0) {
    throw "Grounding regression failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "The grounding regression has completed."
Write-Host "Result files: $logDirectory"
