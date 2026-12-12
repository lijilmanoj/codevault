namespace PowerbiDaxPlugin.Server.Models;

public sealed record ModelTarget(
    Guid Id,
    string Server,
    string Database,
    string DisplayName,
    DateTimeOffset RegisteredAt);

public sealed class RegisterModelRequest
{
    public string Server { get; init; } = "";
    public string Database { get; init; } = "";
}
