# Excel Add-in for Power BI Model Metadata

## Overview

Create an Excel Office Add-in that lets a user define Power BI model metadata in an Excel task pane or derive it from the current workbook, select an open Power BI Desktop model, and apply changes to that model.

The add-in operates locally on the same Windows computer as Excel and Power BI Desktop. It updates the live model; the user saves the PBIX from Power BI Desktop. The add-in does not directly edit or rewrite PBIX files.

Power BI Desktop's External Tools integration supplies the dynamic local server and database identifiers. The user registers each open report by launching the connector from that report's External Tools ribbon; Excel then lists the registered models in an explicit target picker. This avoids undocumented Power BI process or workspace-file discovery.

## Goals

- Let the user select which open Power BI Desktop model, registered from its External Tools ribbon, to update.
- Support metadata entered in the task pane and selected Excel range import.
- Create or update calculated tables, calculated columns, measures, and single-column relationships.
- Validate changes and show the target and change summary before applying.
- Keep workbook and model data on the user's computer.
- Clearly report unsupported operations, failures, and the requirement to save changes in Power BI Desktop.

## Out of scope

- Editing PBIX files that are not open in Power BI Desktop.
- Editing PBIP projects or remote Power BI Service semantic models.
- Saving or rewriting the PBIX container from Excel.
- Cloud relay, file upload, account sign-in, analytics, or telemetry.
- Silently skipping unsupported model objects or applying changes to an implicitly selected model.

## User flow

1. The user opens the add-in task pane in Excel.
2. The user registers each intended report by launching the connector from Power BI Desktop's External Tools ribbon.
3. Excel lists the registered models and shows identifying details such as the model name and local server port.
4. The user explicitly selects one model. If none are registered, or the selected model becomes unavailable, the add-in explains how to recover.
5. The user either enters definitions in the task pane or selects a rectangular Excel range with a header row to create a calculated-table draft.
6. The add-in validates the definitions and displays errors, warnings, the selected model, and a summary of the intended changes.
7. The user explicitly applies the changes. The add-in updates the selected live model and reports success only after the model operation succeeds.
8. The add-in tells the user to save the model in Power BI Desktop to persist the changes to the PBIX.
9. If an operation fails, the add-in reports whether changes were applied, partially applied, or not applied, and offers actionable recovery guidance.

## Functional requirements

### Power BI Desktop target selection

- List models registered through the Power BI Desktop External Tools launcher and expose them as explicit choices.
- Show the model name and server port when available; do not rely only on a generic process name when multiple models are open.
- Never select the first or most recently used model without user confirmation.
- Verify the selected model is still available before applying changes.
- If model discovery or connection is not supported for a particular Power BI Desktop version or configuration, explain the limitation and do not claim that changes were applied.

### Metadata input

- Allow users to enter definitions in the Excel task pane.
- Allow users to select a rectangular workbook range with a header row and turn it into a calculated table definition.
- Limit range import to 250 data rows and 20 columns. Embed selected values as DAX `DATATABLE` string values; the table is not linked to or refreshable from the workbook.
- Validate workbook selections before import and keep cell data local.
- Preserve formulas and expressions as user-provided content; do not silently rewrite DAX.

### Model objects and properties

The initial implementation supports:

- DAX calculated tables and table-level descriptions.
- DAX calculated columns on existing tables, including data type, description, formatting, display folder, and visibility.
- Measures, DAX expressions, descriptions, format strings, and display folders.
- Single-column relationships between existing columns, with one/many cardinality and active state.

Source columns and their data-source definitions are read-only. Hierarchies, roles, perspectives, source/refresh configuration, and unsupported object types must be reported as unsupported and never silently ignored. Power BI Desktop remains the authority for DAX and model-engine validation.

### Validation and applying changes

- Validate required names, uniqueness, data types, DAX/expression presence, references, relationship endpoints, and object dependencies before apply.
- Require relationship endpoints to exist in the selected model before apply; use one-way filter direction.
- Identify conflicts with existing model objects and explain whether each operation creates or updates an object.
- Show the selected target and an understandable change summary before the user applies.
- Require an explicit user action to apply changes to the live model.
- Use a transaction or equivalent all-or-nothing operation if the supported model interface provides one.
- If atomic apply is unavailable and an error can leave partial changes, report the outcome accurately and provide recovery guidance. Do not display a success-shaped fallback.
- Do not automatically save, overwrite, or rewrite the PBIX file. Power BI Desktop is the persistence authority.

### Status and errors

- Display progress during discovery, validation, and apply operations.
- Report actionable errors for unavailable models, unsupported capabilities, invalid metadata, rejected expressions, permission failures, connector failures, and partial apply.
- Distinguish clearly between changes applied to the live model and changes persisted by saving in Power BI Desktop.
- Never report success if the requested operation failed or if the result is unknown.

## Privacy and local security

- Keep workbook contents, metadata, expressions, and model operations on the local computer.
- The local companion connector must listen on loopback only and must not be exposed to the local network.
- Restrict connector requests to the intended Excel add-in origin, authenticate or otherwise verify the local caller, and expose only the operations required for model discovery, validation, and apply.
- Do not include cloud relays, file uploads, analytics, or telemetry.
- Do not log workbook cell contents, DAX expressions, or other sensitive model data.

## Implementation and deployment verification

The MVP uses an Excel Office Add-in task pane and a local Windows connector. The connector is registered as a Power BI Desktop External Tool; Desktop passes the active local server and database identifiers to it. The connector uses the Tabular Object Model (TOM), not PBIX file-format editing.

Before distributing a build, manually verify:

1. Excel can sideload the manifest and read the selected workbook range.
2. The registered External Tools launcher connects to the intended model for each supported Power BI Desktop version.
3. Calculated tables, columns, measures, and relationships applied through TOM appear in Power BI Desktop and can be saved there.
4. Behavior with multiple registered models, a closed model, invalid DAX, and interrupted connections.
5. That unsupported advanced object types remain rejected and no PBIX is written by the connector.

If live editing or the Desktop save workflow cannot be made reliable for a target version, do not distribute that configuration and do not fall back to direct PBIX container modification.

## Acceptance criteria

1. A user can register a model from Power BI Desktop's External Tools ribbon, then explicitly select it in Excel; changes cannot target an unselected model.
2. The user can enter metadata in the task pane or select an Excel range (up to 250 rows by 20 columns) to create a text-valued calculated-table definition.
3. Invalid definitions and unsupported object types are reported before apply with actionable details.
4. The add-in displays the selected model and change summary and requires explicit confirmation before modifying the live model.
5. Supported calculated-table, calculated-column, measure, and single-column relationship changes are applied to the selected live model; unsupported advanced objects are rejected.
6. Discovery, validation, connection, permission, and apply failures are visible; partial outcomes are not reported as full success.
7. Successful live-model changes are visible in Power BI Desktop and can be persisted by saving from Power BI Desktop.
8. Excel does not claim to save or rewrite the PBIX.
9. Workbook and model data remain local; the connector is loopback-only and has no cloud relay or telemetry.
10. The supported Power BI Desktop versions, object types, and known limitations are documented.
