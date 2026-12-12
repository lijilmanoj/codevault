using Microsoft.AnalysisServices.Tabular;
using PowerbiDaxPlugin.Server.Models;

namespace PowerbiDaxPlugin.Server.Services;

public static class ChangeSetValidator
{
    private static readonly HashSet<string> SupportedDataTypes = new(
        Enum.GetNames<DataType>(),
        StringComparer.OrdinalIgnoreCase);
    private static readonly HashSet<string> SupportedCardinalities = new(
        Enum.GetNames<RelationshipEndCardinality>(),
        StringComparer.OrdinalIgnoreCase);

    public static IReadOnlyList<ValidationIssue> Validate(ChangeSet changes)
    {
        var issues = new List<ValidationIssue>();

        if (changes is null)
        {
            return [new ValidationIssue("changes", "A change set is required.")];
        }

        if (changes.Tables is null
            || changes.Columns is null
            || changes.Measures is null
            || changes.Relationships is null
            || changes.Hierarchies is null
            || changes.Roles is null
            || changes.Perspectives is null)
        {
            return [new ValidationIssue("changes", "Change set collections cannot be null.")];
        }

        if (changes.Tables.Any(item => item is null)
            || changes.Columns.Any(item => item is null)
            || changes.Measures.Any(item => item is null)
            || changes.Relationships.Any(item => item is null)
            || changes.Hierarchies.Any(item => item is null)
            || changes.Roles.Any(item => item is null)
            || changes.Perspectives.Any(item => item is null))
        {
            return [new ValidationIssue("changes", "Change set entries cannot be null.")];
        }

        if (changes.Tables.Count == 0
            && changes.Columns.Count == 0
            && changes.Measures.Count == 0
            && changes.Relationships.Count == 0
            && changes.Hierarchies.Count == 0
            && changes.Roles.Count == 0
            && changes.Perspectives.Count == 0)
        {
            issues.Add(new ValidationIssue("changes", "Add at least one model change."));
        }

        AddDuplicateNameIssues(changes.Tables.Select(item => item.Name), "tables", issues);
        AddDuplicateNameIssues(changes.Columns.Select(item => $"{item.TableName}.{item.Name}"), "columns", issues);
        AddDuplicateNameIssues(changes.Measures.Select(item => $"{item.TableName}.{item.Name}"), "measures", issues);
        AddDuplicateNameIssues(changes.Relationships.Select(item => item.Name), "relationships", issues);

        for (var index = 0; index < changes.Tables.Count; index++)
        {
            var table = changes.Tables[index];
            ValidateName(table.Name, $"tables[{index}].name", issues);
            ValidateExpression(table.Expression, $"tables[{index}].expression", issues);
        }

        for (var index = 0; index < changes.Columns.Count; index++)
        {
            var column = changes.Columns[index];
            ValidateName(column.TableName, $"columns[{index}].tableName", issues);
            ValidateName(column.Name, $"columns[{index}].name", issues);
            ValidateExpression(column.Expression, $"columns[{index}].expression", issues);

            if (!SupportedDataTypes.Contains(column.DataType))
            {
                issues.Add(new ValidationIssue(
                    $"columns[{index}].dataType",
                    $"'{column.DataType}' is not a supported tabular data type."));
            }
        }

        for (var index = 0; index < changes.Measures.Count; index++)
        {
            var measure = changes.Measures[index];
            ValidateName(measure.TableName, $"measures[{index}].tableName", issues);
            ValidateName(measure.Name, $"measures[{index}].name", issues);
            ValidateExpression(measure.Expression, $"measures[{index}].expression", issues);
        }

        for (var index = 0; index < changes.Relationships.Count; index++)
        {
            var relationship = changes.Relationships[index];
            ValidateName(relationship.Name, $"relationships[{index}].name", issues);
            ValidateName(relationship.FromTable, $"relationships[{index}].fromTable", issues);
            ValidateName(relationship.FromColumn, $"relationships[{index}].fromColumn", issues);
            ValidateName(relationship.ToTable, $"relationships[{index}].toTable", issues);
            ValidateName(relationship.ToColumn, $"relationships[{index}].toColumn", issues);
            ValidateCardinality(relationship.FromCardinality, $"relationships[{index}].fromCardinality", issues);
            ValidateCardinality(relationship.ToCardinality, $"relationships[{index}].toCardinality", issues);
        }

        AddUnsupportedIssues(changes.Hierarchies, "hierarchies", issues);
        AddUnsupportedIssues(changes.Roles, "roles", issues);
        AddUnsupportedIssues(changes.Perspectives, "perspectives", issues);
        return issues;
    }

    private static void AddDuplicateNameIssues(
        IEnumerable<string> names,
        string field,
        ICollection<ValidationIssue> issues)
    {
        foreach (var duplicate in names
                     .Where(name => !string.IsNullOrWhiteSpace(name))
                     .GroupBy(name => name, StringComparer.OrdinalIgnoreCase)
                     .Where(group => group.Count() > 1)
                     .Select(group => group.Key))
        {
            issues.Add(new ValidationIssue(field, $"'{duplicate}' appears more than once in this change set."));
        }
    }

    private static void AddUnsupportedIssues(
        IEnumerable<UnsupportedChange> changes,
        string objectType,
        ICollection<ValidationIssue> issues)
    {
        foreach (var change in changes)
        {
            issues.Add(new ValidationIssue(
                objectType,
                $"'{change.Name}' was not applied. {objectType} are not supported by this connector yet."));
        }
    }

    private static void ValidateName(string value, string field, ICollection<ValidationIssue> issues)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            issues.Add(new ValidationIssue(field, "A name is required."));
        }
        else if (value.Length > 128)
        {
            issues.Add(new ValidationIssue(field, "Names must be 128 characters or fewer."));
        }
    }

    private static void ValidateExpression(string value, string field, ICollection<ValidationIssue> issues)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            issues.Add(new ValidationIssue(field, "A DAX expression is required."));
        }
        else if (value.Length > 100_000)
        {
            issues.Add(new ValidationIssue(field, "Expressions must be 100,000 characters or fewer."));
        }
    }

    private static void ValidateCardinality(string value, string field, ICollection<ValidationIssue> issues)
    {
        if (!SupportedCardinalities.Contains(value)
            || string.Equals(value, nameof(RelationshipEndCardinality.None), StringComparison.OrdinalIgnoreCase))
        {
            issues.Add(new ValidationIssue(field, "Choose One or Many."));
        }
    }
}
