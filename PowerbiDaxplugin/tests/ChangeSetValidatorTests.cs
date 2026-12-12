using PowerbiDaxPlugin.Server.Models;
using PowerbiDaxPlugin.Server.Services;

namespace PowerbiDaxPlugin.Tests;

public sealed class ChangeSetValidatorTests
{
    [Fact]
    public void AcceptsValidMeasureDefinition()
    {
        var changes = new ChangeSet
        {
            Measures =
            [
                new MeasureChange
                {
                    TableName = "Sales",
                    Name = "Total Sales",
                    Expression = "SUM('Sales'[Amount])"
                }
            ]
        };

        Assert.Empty(ChangeSetValidator.Validate(changes));
    }

    [Fact]
    public void RejectsMissingDaxExpression()
    {
        var changes = new ChangeSet
        {
            Measures = [new MeasureChange { TableName = "Sales", Name = "Total Sales" }]
        };

        var issue = Assert.Single(ChangeSetValidator.Validate(changes));

        Assert.Equal("measures[0].expression", issue.Field);
        Assert.Contains("required", issue.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void RejectsDuplicateTableNamesWithoutCaseSensitivity()
    {
        var changes = new ChangeSet
        {
            Tables =
            [
                new TableChange { Name = "Sales", Expression = "ROW(\"Id\", 1)" },
                new TableChange { Name = "sales", Expression = "ROW(\"Id\", 2)" }
            ]
        };

        var issue = Assert.Single(ChangeSetValidator.Validate(changes));

        Assert.Equal("tables", issue.Field);
        Assert.Contains("appears more than once", issue.Message);
    }

    [Fact]
    public void ReportsUnsupportedAdvancedMetadataInsteadOfIgnoringIt()
    {
        var changes = new ChangeSet
        {
            Roles = [new UnsupportedChange { Name = "Regional access" }],
            Perspectives = [new UnsupportedChange { Name = "Executive view" }],
            Hierarchies = [new UnsupportedChange { Name = "Date hierarchy" }]
        };

        var issues = ChangeSetValidator.Validate(changes);

        Assert.Equal(3, issues.Count);
        Assert.All(issues, issue => Assert.Contains("not supported", issue.Message));
    }

    [Fact]
    public void RejectsUnknownColumnDataType()
    {
        var changes = new ChangeSet
        {
            Columns =
            [
                new ColumnChange
                {
                    TableName = "Sales",
                    Name = "Margin",
                    Expression = "[Revenue] - [Cost]",
                    DataType = "Imaginary"
                }
            ]
        };

        var issue = Assert.Single(ChangeSetValidator.Validate(changes));

        Assert.Equal("columns[0].dataType", issue.Field);
    }

    [Fact]
    public void RejectsInvalidRelationshipCardinality()
    {
        var changes = new ChangeSet
        {
            Relationships =
            [
                new RelationshipChange
                {
                    Name = "Sales to Dates",
                    FromTable = "Sales",
                    FromColumn = "Date",
                    ToTable = "Dates",
                    ToColumn = "Date",
                    FromCardinality = "None"
                }
            ]
        };

        var issue = Assert.Single(ChangeSetValidator.Validate(changes));

        Assert.Equal("relationships[0].fromCardinality", issue.Field);
    }
}
