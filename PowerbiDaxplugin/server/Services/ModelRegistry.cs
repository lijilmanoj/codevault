using System.Collections.Concurrent;
using PowerbiDaxPlugin.Server.Models;

namespace PowerbiDaxPlugin.Server.Services;

public sealed class ModelRegistry
{
    private readonly ConcurrentDictionary<Guid, ModelTarget> _targets = new();

    public IReadOnlyCollection<ModelTarget> List() =>
        _targets.Values.OrderBy(target => target.RegisteredAt).ToArray();

    public ModelTarget Register(string server, string database, string displayName)
    {
        var existing = _targets.Values.FirstOrDefault(target =>
            string.Equals(target.Server, server, StringComparison.OrdinalIgnoreCase)
            && string.Equals(target.Database, database, StringComparison.OrdinalIgnoreCase));

        if (existing is not null)
        {
            var updated = existing with
            {
                DisplayName = displayName,
                RegisteredAt = DateTimeOffset.UtcNow
            };
            _targets[existing.Id] = updated;
            return updated;
        }

        var target = new ModelTarget(
            Guid.NewGuid(),
            server,
            database,
            displayName,
            DateTimeOffset.UtcNow);
        _targets[target.Id] = target;
        return target;
    }

    public bool TryGet(Guid id, out ModelTarget? target) =>
        _targets.TryGetValue(id, out target);
}
