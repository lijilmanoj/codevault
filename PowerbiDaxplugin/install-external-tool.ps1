$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectFile = Join-Path $projectRoot "server\PowerbiDaxPlugin.Server.csproj"
$publishDirectory = Join-Path $env:LOCALAPPDATA "CodeVault\PowerbiDaxPlugin"
$executable = Join-Path $publishDirectory "PowerbiDaxPlugin.Server.exe"
$templatePath = Join-Path $projectRoot "PowerbiDaxPlugin.pbitool.json.template"
$externalToolsRoot = ${env:CommonProgramFiles(x86)}
$externalToolsDirectory = Join-Path $externalToolsRoot "Microsoft Shared\Power BI Desktop\External Tools"
$registrationPath = Join-Path $externalToolsDirectory "CodeVault Excel Metadata.pbitool.json"

if (-not (Test-Path -LiteralPath $projectFile)) {
    throw "Connector project not found: $projectFile"
}

if (-not (Test-Path -LiteralPath $templatePath)) {
    throw "External Tools registration template not found: $templatePath"
}

& dotnet publish $projectFile --configuration Release --runtime win-x64 --self-contained false --output $publishDirectory
if ($LASTEXITCODE -ne 0) {
    throw "Connector publish failed with exit code $LASTEXITCODE."
}

if (-not (Test-Path -LiteralPath $executable)) {
    throw "Published connector executable not found: $executable"
}

if (-not (Test-Path -LiteralPath $externalToolsDirectory)) {
    New-Item -ItemType Directory -Path $externalToolsDirectory -Force | Out-Null
}

$registration = Get-Content -LiteralPath $templatePath -Raw | ConvertFrom-Json
$registration.path = $executable
$registration | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $registrationPath -Encoding UTF8

Write-Host "Registered CodeVault Excel Metadata at:"
Write-Host $registrationPath
Write-Host "Restart Power BI Desktop to load the External Tools entry."
