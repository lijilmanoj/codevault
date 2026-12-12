
```markdown
# Power BI Excel Add-in: Setup and Troubleshooting

## Requirements

- Windows 10 or later
- Power BI Desktop and Excel desktop
- .NET 8 SDK to publish the connector
- .NET 8 runtime to run it

## 1. Allow the installer script for your Windows user

If PowerShell says that running scripts is disabled, first check the current policies:

```powershell
Get-ExecutionPolicy -List
```

If both `MachinePolicy` and `UserPolicy` are `Undefined`, you can allow locally created scripts for your user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Confirm the prompt. This is a per-user setting; avoid changing the policy for the whole computer. If a policy is set for `MachinePolicy` or `UserPolicy`, don't try to override it.

## 2. Fix the publish output location if publishing fails

If publishing reports errors involving `server\publish\publish` or missing files inside `server\publish`, the publish directory is inside the project and may be picked up as input during a later publish.

In `install-external-tool.ps1`, change:

```powershell
$publishDirectory = Join-Path $projectRoot "server\publish"
```

to:

```powershell
$publishDirectory = Join-Path $env:LOCALAPPDATA "CodeVault\PowerbiDaxPlugin"
```

The executable and External Tools registration paths are derived from this variable.

## 3. Install the Power BI External Tool

1. Close Power BI Desktop.
2. Open PowerShell as administrator.
3. Run:

   ```powershell
   cd "C:\Users\lijil\Documents\codevault\PowerbiDaxplugin"
   .\install-external-tool.ps1
   ```

The installer publishes the connector and writes a registration file to the shared Power BI Desktop External Tools folder. It does not modify a PBIX file or install the Excel add-in.

## 4. Start the connector and register a report

1. Run `start-plugin.bat` from the add-in folder.
2. Approve the local HTTPS certificate prompt if you trust the project.
3. Keep the terminal open while Excel uses the add-in.
4. Restart Power BI Desktop. Open the report and click **CodeVault Excel Metadata** on its **External Tools** ribbon.
5. In Excel, open the add-in task pane, refresh the model list, and select the registered model.

Register each open report this way. The connector's list of registered reports lasts only while that connector process is running.

## 5. Stop the connector

In the terminal running `start-plugin.bat`, press **Ctrl+C**. If prompted to terminate the batch job, type `Y` and press Enter. Excel cannot connect while the connector is stopped.

## Troubleshooting: “Application Control policy has blocked this file”

This is separate from PowerShell's script execution policy and the HTTPS certificate. Windows is blocking the connector executable.

1. Check **Windows Security → App & browser control → Smart App Control settings**.
2. If Smart App Control is off, check **Event Viewer → Applications and Services Logs → Microsoft → Windows → CodeIntegrity → Operational** for an event at the time of the block.
3. If needed, also check **Microsoft → Windows → AppLocker → EXE and DLL**.
4. Review the event details before changing security settings. Turning off Smart App Control is a broad security change, not an exception just for this connector; read Windows' warning carefully before deciding.

Registering the External Tool does not approve or unblock its executable.
```