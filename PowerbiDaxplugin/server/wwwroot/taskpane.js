"use strict";

import { buildDataTableExpression } from "./table-import.mjs";

const changes = {
  tables: [],
  columns: [],
  measures: [],
  relationships: [],
  hierarchies: [],
  roles: [],
  perspectives: []
};

let apiToken = "";
let lastValidationPassed = false;
let lastOperations = [];

const byId = (id) => document.getElementById(id);

function setStatus(message, kind = "") {
  const status = byId("status");
  status.textContent = message;
  status.className = kind;
}

function setImportStatus(message, kind = "") {
  const status = byId("import-status");
  status.textContent = message;
  status.className = kind;
}

function setBusy(isBusy) {
  document.querySelectorAll("input, select, textarea, button")
    .forEach((control) => { control.disabled = isBusy; });
  if (!isBusy) {
    byId("apply").disabled = !lastValidationPassed;
  }
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("Authorization", `Bearer ${apiToken}`);
  if (options.body) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(path, { ...options, headers });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const schemaErrors = payload.errors
      ? Object.entries(payload.errors)
        .flatMap(([field, messages]) => messages.map((message) => `${field}: ${message}`))
        .join("\n")
      : "";
    const detail = payload.detail || payload.message || schemaErrors || `Request failed (${response.status}).`;
    throw new Error(detail);
  }
  return payload;
}

function readInput(id) {
  return byId(id).value.trim();
}

function selectedTargetId() {
  return byId("model-select").value;
}

function updateChangeList() {
  const list = byId("change-list");
  list.replaceChildren();

  const groups = [
    ["tables", "Table"],
    ["columns", "Calculated column"],
    ["measures", "Measure"],
    ["relationships", "Relationship"]
  ];

  for (const [key, label] of groups) {
    changes[key].forEach((item, index) => {
      const row = document.createElement("li");
      const name = key === "tables"
        ? item.name
        : key === "relationships"
          ? `${item.fromTable}[${item.fromColumn}] -> ${item.toTable}[${item.toColumn}] (${item.name})`
          : `${item.tableName}.${item.name}`;
      row.textContent = `${label}: ${name} `;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "secondary";
      remove.textContent = "Remove";
      remove.addEventListener("click", () => {
        changes[key].splice(index, 1);
        invalidateValidation();
        updateChangeList();
      });
      row.append(remove);
      list.append(row);
    });
  }
}

function invalidateValidation() {
  lastValidationPassed = false;
  lastOperations = [];
  byId("apply").disabled = true;
}

function addChange(key, item) {
  changes[key].push(item);
  invalidateValidation();
  updateChangeList();
  setStatus("Change added. Validate the complete change set before applying.");
}

async function importSelection() {
  if (!window.Excel || !window.Office) {
    setImportStatus("Open this pane in Excel to import a workbook selection.", "error");
    return;
  }

  setImportStatus("Reading the selected range…");
  const importControls = [
    byId("import-selection"),
    byId("import-table-name"),
    byId("table-name"),
    byId("table-expression"),
    byId("table-description"),
    byId("add-table")
  ];
  importControls.forEach((control) => { control.disabled = true; });
  try {
    const selection = await Excel.run(async (context) => {
      const range = context.workbook.getSelectedRange();
      range.load(["text", "values", "rowCount", "columnCount"]);
      await context.sync();
      return {
        text: range.text,
        rowCount: range.rowCount,
        columnCount: range.columnCount
      };
    });

    if (selection.rowCount < 2 || selection.columnCount < 1) {
      throw new Error("Select at least one header row and one data row.");
    }
    if (selection.rowCount > 251 || selection.columnCount > 20) {
      throw new Error("Selection limit is 250 data rows and 20 columns.");
    }

    const headers = selection.text[0].map((value, index) => {
      const header = String(value ?? "").trim();
      return header || `Column${index + 1}`;
    });
    const uniqueHeaders = [];
    const used = new Set();
    for (const header of headers) {
      let candidate = header;
      let suffix = 2;
      while (used.has(candidate.toLocaleLowerCase())) {
        candidate = `${header}_${suffix++}`;
      }
      used.add(candidate.toLocaleLowerCase());
      uniqueHeaders.push(candidate);
    }
    const rows = selection.text.slice(1).map((row) => row.map((value) => String(value ?? "")));
    const expression = buildDataTableExpression(uniqueHeaders, rows);
    if (expression.length > 90_000) {
      throw new Error("The generated DAX expression is too large. Select fewer cells.");
    }

    byId("table-expression").value = expression;
    byId("table-name").value = readInput("import-table-name") || "ExcelImport";
    byId("table-description").value = `Imported from the selected Excel range as text (${rows.length} rows, ${uniqueHeaders.length} columns).`;
    byId("import-status").textContent = `Prepared ${rows.length} row(s) and ${uniqueHeaders.length} column(s). Values will be embedded in the calculated-table expression.`;
    byId("import-status").className = "success";
  } catch (error) {
    setImportStatus(error.message, "error");
  } finally {
    importControls.forEach((control) => { control.disabled = false; });
  }
}

function addTable() {
  addChange("tables", {
    name: readInput("table-name"),
    expression: readInput("table-expression"),
    description: readInput("table-description")
  });
}

function addColumn() {
  addChange("columns", {
    tableName: readInput("column-table"),
    name: readInput("column-name"),
    expression: readInput("column-expression"),
    dataType: readInput("column-type"),
    description: readInput("column-description"),
    formatString: readInput("column-format"),
    displayFolder: readInput("column-folder"),
    isHidden: byId("column-hidden").checked
  });
}

function addMeasure() {
  addChange("measures", {
    tableName: readInput("measure-table"),
    name: readInput("measure-name"),
    expression: readInput("measure-expression"),
    description: readInput("measure-description"),
    formatString: readInput("measure-format"),
    displayFolder: readInput("measure-folder"),
    isHidden: byId("measure-hidden").checked
  });
}

function addRelationship() {
  addChange("relationships", {
    name: readInput("relationship-name"),
    fromTable: readInput("from-table"),
    fromColumn: readInput("from-column"),
    toTable: readInput("to-table"),
    toColumn: readInput("to-column"),
    fromCardinality: readInput("from-cardinality"),
    toCardinality: readInput("to-cardinality"),
    isActive: byId("relationship-active").checked
  });
}

async function refreshModels() {
  const select = byId("model-select");
  const previous = select.value;
  select.replaceChildren(new Option("Loading registered models…", ""));
  try {
    const models = await api("/api/models");
    select.replaceChildren(new Option(
      models.length ? "Select a model…" : "No model registered",
      ""
    ));
    for (const model of models) {
      const option = new Option(`${model.displayName} — ${model.server}`, model.id);
      select.append(option);
    }
    if (models.some((model) => model.id === previous)) {
      select.value = previous;
    }
    setStatus(models.length
      ? "Models registered from Power BI Desktop are available."
      : "No model registered. In Power BI Desktop, click CodeVault Excel Metadata under External Tools.");
  } catch (error) {
    select.replaceChildren(new Option("Connector unavailable", ""));
    setStatus(error.message, "error");
  }
}

function requestBody() {
  const targetId = selectedTargetId();
  if (!targetId) {
    throw new Error("Select a registered Power BI Desktop model first.");
  }
  return { targetId, changes };
}

async function validateChanges() {
  invalidateValidation();
  setBusy(true);
  setStatus("Validating changes against the selected live model…");
  try {
    const result = await api("/api/validate", {
      method: "POST",
      body: JSON.stringify(requestBody())
    });
    if (!result.valid) {
      setStatus(result.issues.map((issue) => `${issue.field}: ${issue.message}`).join("\n"), "error");
      return;
    }
    lastOperations = result.operations;
    lastValidationPassed = true;
    byId("apply").disabled = false;
    const operationSummary = lastOperations
      .map((operation) => `${operation.action} ${operation.objectType}: ${operation.name}`)
      .join("\n");
    setStatus(
      `Structural validation passed. Power BI Desktop validates DAX during apply.\n${operationSummary}`,
      "success"
    );
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function applyChanges() {
  if (!lastValidationPassed) {
    setStatus("Validate the change set again before applying.", "error");
    return;
  }

  const counts = [
    `${changes.tables.length} table(s)`,
    `${changes.columns.length} calculated column(s)`,
    `${changes.measures.length} measure(s)`,
    `${changes.relationships.length} relationship(s)`
  ].join(", ");
  const targetLabel = byId("model-select").selectedOptions[0]?.textContent || "selected model";
  const operationSummary = lastOperations
    .map((operation) => `${operation.action} ${operation.objectType}: ${operation.name}`)
    .join("\n");
  if (!window.confirm(
    `Apply these changes to ${targetLabel}?\n\n${counts}\n${operationSummary}\n\nSave the PBIX later in Power BI Desktop.`
  )) {
    return;
  }

  lastValidationPassed = false;
  setBusy(true);
  setStatus("Applying changes to the live model…");
  try {
    const result = await api("/api/apply", {
      method: "POST",
      body: JSON.stringify(requestBody())
    });
    lastValidationPassed = false;
    setStatus(
      `Applied ${result.tables} table(s), ${result.columns} calculated column(s), ${result.measures} measure(s), and ${result.relationships} relationship(s) to the live model. Save the PBIX in Power BI Desktop.`,
      "success"
    );
    changes.tables = [];
    changes.columns = [];
    changes.measures = [];
    changes.relationships = [];
    updateChangeList();
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function initialize() {
  try {
    const configResponse = await fetch("/api/config", { cache: "no-store" });
    if (!configResponse.ok) {
      throw new Error("The local connector is unavailable. Start it with start-plugin.bat.");
    }
    const config = await configResponse.json();
    apiToken = config.token;
  } catch (error) {
    setStatus(error.message, "error");
    return;
  }

  byId("refresh-models").addEventListener("click", refreshModels);
  byId("model-select").addEventListener("change", invalidateValidation);
  byId("import-selection").addEventListener("click", importSelection);
  byId("add-table").addEventListener("click", addTable);
  byId("add-column").addEventListener("click", addColumn);
  byId("add-measure").addEventListener("click", addMeasure);
  byId("add-relationship").addEventListener("click", addRelationship);
  byId("clear-changes").addEventListener("click", () => {
    for (const values of Object.values(changes)) {
      values.length = 0;
    }
    invalidateValidation();
    updateChangeList();
    setStatus("Change set cleared.");
  });
  byId("validate").addEventListener("click", validateChanges);
  byId("apply").addEventListener("click", applyChanges);

  if (window.Office) {
    Office.onReady(() => {
      void refreshModels();
    });
  } else {
    setStatus("Open this task pane inside Excel to use workbook import.");
    void refreshModels();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  void initialize();
});
