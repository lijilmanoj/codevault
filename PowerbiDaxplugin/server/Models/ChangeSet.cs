namespace PowerbiDaxPlugin.Server.Models;

public sealed class ApplyRequest
{
    public Guid TargetId { get; init; }
    public ChangeSet Changes { get; init; } = new();
}

public sealed class ChangeSet
{
    public List<TableChange> Tables { get; init; } = [];
    public List<ColumnChange> Columns { get; init; } = [];
    public List<MeasureChange> Measures { get; init; } = [];
    public List<RelationshipChange> Relationships { get; init; } = [];
    public List<UnsupportedChange> Hierarchies { get; init; } = [];
    public List<UnsupportedChange> Roles { get; init; } = [];
    public List<UnsupportedChange> Perspectives { get; init; } = [];
}

public sealed class TableChange
{
    public string Name { get; init; } = "";
    public string Description { get; init; } = "";
    public string Expression { get; init; } = "";
}

public sealed class ColumnChange
{
    public string TableName { get; init; } = "";
    public string Name { get; init; } = "";
    public string Expression { get; init; } = "";
    public string DataType { get; init; } = "String";
    public string Description { get; init; } = "";
    public string FormatString { get; init; } = "";
    public string DisplayFolder { get; init; } = "";
    public bool IsHidden { get; init; }
}

public sealed class MeasureChange
{
    public string TableName { get; init; } = "";
    public string Name { get; init; } = "";
    public string Expression { get; init; } = "";
    public string Description { get; init; } = "";
    public string FormatString { get; init; } = "";
    public string DisplayFolder { get; init; } = "";
    public bool IsHidden { get; init; }
}

public sealed class RelationshipChange
{
    public string Name { get; init; } = "";
    public string FromTable { get; init; } = "";
    public string FromColumn { get; init; } = "";
    public string ToTable { get; init; } = "";
    public string ToColumn { get; init; } = "";
    public string FromCardinality { get; init; } = "Many";
    public string ToCardinality { get; init; } = "One";
    public bool IsActive { get; init; } = true;
}

public sealed class UnsupportedChange
{
    public string Name { get; init; } = "";
}

public sealed record ValidationIssue(string Field, string Message);

public sealed record PlannedOperation(string Action, string ObjectType, string Name);

public sealed record ModelValidationResult(
    bool Valid,
    IReadOnlyList<ValidationIssue> Issues,
    IReadOnlyList<PlannedOperation> Operations);
