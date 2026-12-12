# CodeVault Excel Power BI Metadata Add-in

This local Excel Office Add-in can prepare and apply calculated tables, calculated columns, measures, and single-column relationships to an open Power BI Desktop model. The user must save the PBIX in Power BI Desktop after applying changes.

The add-in uses Power BI Desktop's documented External Tools integration to receive the active model's local server and database identifiers. Because Power BI assigns these values dynamically, each open report must be registered from its External Tools ribbon before it appears in Excel.

## Requirements

- Windows 10 or later.
- Power BI Desktop with External Tools support (not Power BI Desktop for Report Server).
- Excel desktop with support for Office Add-ins and ExcelApi 1.1.
- .NET 8 runtime to run the published connector; .NET 8 SDK to build and install it.
- Power BI Desktop and Excel running under the same Windows user.

## Start the local connector

1. Open a terminal in this directory and run `start-plugin.bat`.
2. Approve the one-time local HTTPS development certificate prompt. The connector listens only on `https://localhost:7443`.
3. Keep the connector running while Excel uses the add-in.

The certificate is needed because Office Add-ins require HTTPS. The web task pane and its API use the same local origin; worksheet data is not sent to a cloud service. The task pane loads the standard Office.js library from Microsoft's Office CDN.

## Register the Power BI Desktop External Tool

1. Close Power BI Desktop.
2. Run PowerShell as Administrator in this directory.
3. Run `.\install-external-tool.ps1`.
4. Start Power BI Desktop again. For each report you want to make available, click **CodeVault Excel Metadata** on that report's **External Tools** ribbon.
5. In Excel, refresh the target-model list and choose the intended model. If the connector was started after a report was opened, click the External Tools entry again to register it.

The External Tools registration is installed under the machine-wide Power BI Desktop tools directory and may require administrator privileges. The connector keeps its target list only for the current process; restart it and re-register each open report after a restart.

## Sideload the Excel add-in

1. In Excel, open **Insert > Get Add-ins > My Add-ins**.
2. Choose **Upload My Add-in**, then select `manifest.xml` from this directory.
3. Open the **CodeVault Power BI Metadata** task pane from **My Add-ins**.

For development, Excel must trust the local HTTPS certificate. If the task pane cannot load, run `dotnet dev-certs https --trust` from the same Windows user account and restart Excel.

## Use

- Select a registered Power BI Desktop model explicitly.
- Enter DAX calculated-table, calculated-column, or measure definitions, or define a relationship between columns that already exist in the model.
- To import a worksheet range, select a rectangular range with headers in its first row and choose **Import selection**. The first row becomes column names; the selected values are embedded as text in a DAX `DATATABLE` calculated-table expression. Selection is limited to 250 data rows and 20 columns. Review the generated expression before adding it.
- Validate the complete change set against the selected live model. Fix every reported issue before applying.
- Choose **Apply to live model** and confirm the target. After success, save the PBIX in Power BI Desktop.

## Current support boundaries

- Tables are calculated tables with a supplied DAX expression. Workbook-range import creates a calculated table whose values are embedded as text; it is not a linked Excel source or refreshable data connection.
- Columns are calculated columns. Existing source/data columns are not changed, and columns on a newly created table must be defined by that table's DAX expression.
- Measures can be created or updated with expression, description, format string, display folder, and visibility.
- Single-column relationships can be created or updated only when both endpoint columns already exist. Choose One/Many cardinality; filter direction is one-way.
- Hierarchies, roles, perspectives, source-column creation, and automatic source/refresh configuration are not implemented. Requests for the modeled advanced object types are rejected rather than ignored.
- The target picker lists models registered by launching the External Tools entry, not every Power BI process discovered by undocumented probing.
- Validation can check metadata structure and references; Power BI Desktop remains the authority for DAX and model-engine validation.
- If an apply call fails while `SaveChanges` is running, the connector reports an unknown outcome. Inspect the live model in Power BI Desktop before retrying.

## Development and tests

Build the connector:

```powershell
dotnet build .\server\PowerbiDaxPlugin.Server.csproj
```

Run focused tests:

```powershell
dotnet test .\tests\PowerbiDaxPlugin.Tests.csproj
node --test .\tests\import-table.test.mjs
```
