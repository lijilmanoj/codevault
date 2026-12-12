import test from "node:test";
import assert from "node:assert/strict";
import { buildDataTableExpression } from "../server/wwwroot/table-import.mjs";

test("builds a calculated table expression from string cells", () => {
  assert.equal(
    buildDataTableExpression(["Name", "Region"], [["Ada", "West"], ["Lin", "East"]]),
    'DATATABLE("Name", STRING, "Region", STRING, {{"Ada", "West"}, {"Lin", "East"}})'
  );
});

test("escapes quotes and flattens line breaks in cell values", () => {
  assert.equal(
    buildDataTableExpression(['Customer "Name"'], [["Ada\nLovelace"]]),
    'DATATABLE("Customer ""Name""", STRING, {{"Ada Lovelace"}})'
  );
});

test("replaces non-printable control characters in cell values", () => {
  assert.equal(
    buildDataTableExpression(["Value"], [["A\u0001B"]]),
    'DATATABLE("Value", STRING, {{"A B"}})'
  );
});

test("rejects rows with a different number of values than headers", () => {
  assert.throws(
    () => buildDataTableExpression(["Name", "Region"], [["Ada"]]),
    /one value for each column/
  );
});
