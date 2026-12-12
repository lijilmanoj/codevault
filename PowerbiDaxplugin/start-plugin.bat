@echo off
setlocal
cd /d "%~dp0"
set ASPNETCORE_ENVIRONMENT=Development

dotnet dev-certs https --trust
if errorlevel 1 (
    echo Could not create or trust the local HTTPS development certificate.
    exit /b 1
)

dotnet run --project "server\PowerbiDaxPlugin.Server.csproj" --configuration Release --no-launch-profile
