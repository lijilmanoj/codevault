function quoteDaxString(value) {
  return `"${String(value ?? "")
    .replace(/\r\n|\r|\n/g, " ")
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, " ")
    .replace(/"/g, '""')}"`;
}

export function buildDataTableExpression(headers, rows) {
  if (!Array.isArray(headers) || headers.length === 0) {
    throw new Error("At least one column header is required.");
  }
  if (!Array.isArray(rows) || rows.some((row) => !Array.isArray(row) || row.length !== headers.length)) {
    throw new Error("Every data row must contain one value for each column.");
  }

  const columnArgs = headers.map((header) => `${quoteDaxString(header)}, STRING`);
  const rowArgs = rows.map((row) => `{${headers.map((_, index) => quoteDaxString(row[index])).join(", ")}}`);
  return `DATATABLE(${[...columnArgs, `{${rowArgs.join(", ")}}`].join(", ")})`;
}
