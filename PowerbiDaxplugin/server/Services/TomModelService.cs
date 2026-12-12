using Microsoft.AnalysisServices.Tabular;
using PowerbiDaxPlugin.Server.Models;
using AnalysisDatabase = Microsoft.AnalysisServices.Database;
using AnalysisServer = Microsoft.AnalysisServices.Server;
using AnalysisServices = Microsoft.AnalysisServices;
using System.Net;

namespace PowerbiDaxPlugin.Server.Services;

public sealed class ModelConnectorException(
    string message,
    string outcome,
    Exception? innerException = null) : Exception(message, innerException)
{
    public string Outcome { get; } = outcome;
}

public sealed record ApplyResult(
    string Outcome,
    int Tables,
    int Columns,
    int Measures,
    int Relationships);

public sealed class TomModelService
{
    public string Inspect(string serverName, string databaseName)
    {
        var target = new ModelTarget(Guid.Empty, serverName, databaseName, "", DateTimeOffset.UtcNow);
        var server = Connect(target);

        try
        {
            var database = FindDatabase(server, databaseName);
            return string.IsNullOrWhiteSpace(database.Model?.Name)
                ? database.Name
                : database.Model.Name;
        }
        finally
        {
            server.Disconnect();
        }
    }

    public ModelValidationResult Validate(ModelTarget target, ChangeSet changes)
    {
        var issues = ChangeSetValidator.Validate(changes).ToList();
        if (issues.Count > 0)
        {
            return new ModelValidationResult(false, issues, []);
        }

        var server = Connect(target);
        try
        {
            var database = FindDatabase(server, target.Database);
            ValidateAgainstModel(database.Model, changes, issues);
            var operations = issues.Count == 0
                ? PlanOperations(database.Model, changes)
                : [];
            return new ModelValidationResult(issues.Count == 0, issues, operations);
        }
        finally
        {
            server.Disconnect();
        }
    }

    public ApplyResult Apply(ModelTarget target, ChangeSet changes)
    {
        var issues = ChangeSetValidator.Validate(changes);
        if (issues.Count > 0)
        {
            throw new ModelConnectorException(
                string.Join(Environment.NewLine, issues.Select(issue => $"{issue.Field}: {issue.Message}")),
                "not-applied");
        }

        var server = Connect(target);
        var saveStarted = false;
        try
        {
            var database = FindDatabase(server, target.Database);
            var model = database.Model;
            var modelIssues = new List<ValidationIssue>();
            ValidateAgainstModel(model, changes, modelIssues);
            if (modelIssues.Count > 0)
            {
                throw new ModelConnectorException(
                    string.Join(Environment.NewLine, modelIssues.Select(issue => $"{issue.Field}: {issue.Message}")),
                    "not-applied");
            }

            ApplyTables(model, changes.Tables);
            ApplyColumns(model, changes.Columns);
            ApplyMeasures(model, changes.Measures);
            ApplyRelationships(model, changes.Relationships);

            saveStarted = true;
            model.SaveChanges();

            return new ApplyResult(
                "applied-in-memory",
                changes.Tables.Count,
                changes.Columns.Count,
                changes.Measures.Count,
                changes.Relationships.Count);
        }
        catch (AnalysisServices.AmoException exception)
        {
            var outcome = saveStarted ? "unknown" : "not-applied";
            var detail = string.IsNullOrWhiteSpace(exception.Message)
                ? "Power BI Desktop rejected the model operation."
                : exception.Message;
            throw new ModelConnectorException(
                $"Power BI Desktop could not complete the model change. Outcome: {outcome}. {detail}",
                outcome,
                exception);
        }
        finally
        {
            server.Disconnect();
        }
    }

    private static AnalysisServer Connect(ModelTarget target)
    {
        ValidateLocalTarget(target.Server, target.Database);
        var server = new AnalysisServer();
        var connectionString =
            $"Data Source={target.Server};Initial Catalog={target.Database};Integrated Security=SSPI;Application Name=CodeVault Excel Power BI Connector;";
        try
        {
            server.Connect(connectionString);
            return server;
        }
        catch (AnalysisServices.ConnectionException exception)
        {
            throw new ModelConnectorException(
                $"Could not connect to the selected Power BI Desktop model at {target.Server}. Confirm that the report is still open and re-register it from Power BI Desktop. {exception.Message}",
                "not-applied",
                exception);
        }
        catch (AnalysisServices.AmoException exception)
        {
            throw new ModelConnectorException(
                $"Power BI Desktop refused the connection to {target.Server}. Confirm that the report is open and register it again from the External Tools ribbon. {exception.Message}",
                "not-applied",
                exception);
        }
    }

    private static void ValidateLocalTarget(string serverName, string databaseName)
    {
        var parsed = Uri.TryCreate($"tcp://{serverName}", UriKind.Absolute, out var serverUri);
        var isLoopback = parsed
            && serverUri is not null
            && string.IsNullOrEmpty(serverUri.UserInfo)
            && serverUri.AbsolutePath == "/"
            && string.IsNullOrEmpty(serverUri.Query)
            && string.IsNullOrEmpty(serverUri.Fragment)
            && (string.Equals(serverUri.Host, "localhost", StringComparison.OrdinalIgnoreCase)
                || (IPAddress.TryParse(serverUri.Host, out var address) && IPAddress.IsLoopback(address)));
        if (!isLoopback || serverUri!.Port is < 1 or > 65535)
        {
            throw new ModelConnectorException(
                "Only a local Power BI Desktop model on localhost can be connected.",
                "not-applied");
        }

        if (!Guid.TryParse(databaseName, out _))
        {
            throw new ModelConnectorException(
                "The registered database identifier is not a Power BI Desktop model identifier.",
                "not-applied");
        }
    }

    private static AnalysisDatabase FindDatabase(AnalysisServer server, string databaseName)
    {
        var database = server.Databases.FindByName(databaseName);
        return database ?? throw new ModelConnectorException(
            "The selected model is no longer available. Re-register it from Power BI Desktop.",
            "not-applied");
    }

    private static void ValidateAgainstModel(Model model, ChangeSet changes, ICollection<ValidationIssue> issues)
    {
        foreach (var tableChange in changes.Tables)
        {
            var table = FindByName(model.Tables, tableChange.Name);
            if (table is not null
                && (table.Partitions.Count != 1
                    || table.Partitions[0].Source is not CalculatedPartitionSource))
            {
                issues.Add(new ValidationIssue(
                    $"tables.{tableChange.Name}",
                    "Only single-partition calculated tables can have their DAX expression updated by this connector."));
            }
        }

        foreach (var columnChange in changes.Columns)
        {
            var table = FindByName(model.Tables, columnChange.TableName);
            if (table is null && !changes.Tables.Any(item =>
                    string.Equals(item.Name, columnChange.TableName, StringComparison.OrdinalIgnoreCase)))
            {
                issues.Add(new ValidationIssue(
                    $"columns.{columnChange.Name}",
                    $"Table '{columnChange.TableName}' does not exist in the selected model or change set."));
                continue;
            }

            if (table is null)
            {
                issues.Add(new ValidationIssue(
                    $"columns.{columnChange.Name}",
                    "Add calculated columns to an existing table; columns on a newly created calculated table are derived from its table expression."));
                continue;
            }

            var existingColumn = FindByName(table.Columns, columnChange.Name);
            if (existingColumn is not null && existingColumn is not CalculatedColumn)
            {
                issues.Add(new ValidationIssue(
                    $"columns.{columnChange.Name}",
                    "This connector only changes calculated columns. Source columns are not modified."));
            }
        }

        foreach (var measureChange in changes.Measures)
        {
            if (FindByName(model.Tables, measureChange.TableName) is null
                && !changes.Tables.Any(item =>
                    string.Equals(item.Name, measureChange.TableName, StringComparison.OrdinalIgnoreCase)))
            {
                issues.Add(new ValidationIssue(
                    $"measures.{measureChange.Name}",
                    $"Table '{measureChange.TableName}' does not exist in the selected model or change set."));
            }
        }

        foreach (var relationshipChange in changes.Relationships)
        {
            var fromTable = FindByName(model.Tables, relationshipChange.FromTable);
            var toTable = FindByName(model.Tables, relationshipChange.ToTable);
            var fromColumn = fromTable is null ? null : FindByName(fromTable.Columns, relationshipChange.FromColumn);
            var toColumn = toTable is null ? null : FindByName(toTable.Columns, relationshipChange.ToColumn);

            if (fromColumn is null || toColumn is null)
            {
                issues.Add(new ValidationIssue(
                    $"relationships.{relationshipChange.Name}",
                    "Both relationship columns must already exist in the selected model."));
            }

            var existingRelationship = FindByName(model.Relationships, relationshipChange.Name);
            if (existingRelationship is not null && existingRelationship is not SingleColumnRelationship)
            {
                issues.Add(new ValidationIssue(
                    $"relationships.{relationshipChange.Name}",
                    "Only single-column relationships can be updated by this connector."));
            }
        }
    }

    private static void ApplyTables(Model model, IEnumerable<TableChange> changes)
    {
        foreach (var change in changes)
        {
            var table = FindByName(model.Tables, change.Name);
            if (table is null)
            {
                table = new Table
                {
                    Name = change.Name,
                    Description = change.Description
                };
                table.Partitions.Add(new Partition
                {
                    Name = $"{change.Name} Partition",
                    Source = new CalculatedPartitionSource { Expression = change.Expression }
                });
                model.Tables.Add(table);
                continue;
            }

            table.Description = change.Description;
            var partition = table.Partitions.FirstOrDefault(item =>
                item.Source is CalculatedPartitionSource);
            if (partition?.Source is CalculatedPartitionSource calculatedSource)
            {
                calculatedSource.Expression = change.Expression;
            }
        }
    }

    private static void ApplyColumns(Model model, IEnumerable<ColumnChange> changes)
    {
        foreach (var change in changes)
        {
            var table = FindByName(model.Tables, change.TableName)
                ?? throw new ModelConnectorException(
                    $"Table '{change.TableName}' is unavailable.",
                    "not-applied");
            var column = FindByName(table.Columns, change.Name);
            if (column is null)
            {
                column = new CalculatedColumn
                {
                    Name = change.Name,
                    Expression = change.Expression,
                };
                table.Columns.Add(column);
            }
            else if (column is CalculatedColumn calculatedColumn)
            {
                calculatedColumn.Expression = change.Expression;
            }

            column.DataType = Enum.Parse<DataType>(change.DataType, ignoreCase: true);
            column.Description = change.Description;
            column.FormatString = change.FormatString;
            column.DisplayFolder = change.DisplayFolder;
            column.IsHidden = change.IsHidden;
        }
    }

    private static void ApplyMeasures(Model model, IEnumerable<MeasureChange> changes)
    {
        foreach (var change in changes)
        {
            var table = FindByName(model.Tables, change.TableName)
                ?? throw new ModelConnectorException(
                    $"Table '{change.TableName}' is unavailable.",
                    "not-applied");
            var measure = FindByName(table.Measures, change.Name);
            if (measure is null)
            {
                measure = new Measure { Name = change.Name };
                table.Measures.Add(measure);
            }

            measure.Expression = change.Expression;
            measure.Description = change.Description;
            measure.FormatString = change.FormatString;
            measure.DisplayFolder = change.DisplayFolder;
            measure.IsHidden = change.IsHidden;
        }
    }

    private static void ApplyRelationships(Model model, IEnumerable<RelationshipChange> changes)
    {
        foreach (var change in changes)
        {
            var fromTable = FindByName(model.Tables, change.FromTable)
                ?? throw new ModelConnectorException($"Table '{change.FromTable}' is unavailable.", "not-applied");
            var toTable = FindByName(model.Tables, change.ToTable)
                ?? throw new ModelConnectorException($"Table '{change.ToTable}' is unavailable.", "not-applied");
            var fromColumn = FindByName(fromTable.Columns, change.FromColumn)
                ?? throw new ModelConnectorException($"Column '{change.FromColumn}' is unavailable.", "not-applied");
            var toColumn = FindByName(toTable.Columns, change.ToColumn)
                ?? throw new ModelConnectorException($"Column '{change.ToColumn}' is unavailable.", "not-applied");
            var existingRelationship = FindByName(model.Relationships, change.Name);
            SingleColumnRelationship relationship;
            if (existingRelationship is null)
            {
                relationship = new SingleColumnRelationship { Name = change.Name };
                model.Relationships.Add(relationship);
            }
            else if (existingRelationship is SingleColumnRelationship singleColumnRelationship)
            {
                relationship = singleColumnRelationship;
            }
            else
            {
                throw new ModelConnectorException(
                    $"Relationship '{change.Name}' is not a single-column relationship.",
                    "not-applied");
            }

            relationship.FromColumn = fromColumn;
            relationship.ToColumn = toColumn;
            relationship.FromCardinality = Enum.Parse<RelationshipEndCardinality>(
                change.FromCardinality,
                ignoreCase: true);
            relationship.ToCardinality = Enum.Parse<RelationshipEndCardinality>(
                change.ToCardinality,
                ignoreCase: true);
            relationship.CrossFilteringBehavior = CrossFilteringBehavior.OneDirection;
            relationship.IsActive = change.IsActive;
        }
    }

    private static T? FindByName<T>(IEnumerable<T> values, string name)
        where T : NamedMetadataObject =>
        values.FirstOrDefault(value => string.Equals(value.Name, name, StringComparison.OrdinalIgnoreCase));

    private static IReadOnlyList<PlannedOperation> PlanOperations(Model model, ChangeSet changes)
    {
        var operations = new List<PlannedOperation>();
        foreach (var table in changes.Tables)
        {
            operations.Add(new PlannedOperation(
                FindByName(model.Tables, table.Name) is null ? "Create" : "Update",
                "table",
                table.Name));
        }

        foreach (var column in changes.Columns)
        {
            var table = FindByName(model.Tables, column.TableName)!;
            operations.Add(new PlannedOperation(
                FindByName(table.Columns, column.Name) is null ? "Create" : "Update",
                "calculated column",
                $"{column.TableName}.{column.Name}"));
        }

        foreach (var measure in changes.Measures)
        {
            var table = FindByName(model.Tables, measure.TableName);
            operations.Add(new PlannedOperation(
                table is null || FindByName(table.Measures, measure.Name) is null ? "Create" : "Update",
                "measure",
                $"{measure.TableName}.{measure.Name}"));
        }

        foreach (var relationship in changes.Relationships)
        {
            operations.Add(new PlannedOperation(
                FindByName(model.Relationships, relationship.Name) is null ? "Create" : "Update",
                "relationship",
                relationship.Name));
        }

        return operations;
    }
}
