using System.Security.Cryptography;

namespace PowerbiDaxPlugin.Server.Services;

public static class ConnectorTokenStore
{
    public static string GetOrCreate()
    {
        var directory = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "CodeVault",
            "PowerbiDaxPlugin");
        Directory.CreateDirectory(directory);

        var tokenPath = Path.Combine(directory, "connector.token");
        if (File.Exists(tokenPath))
        {
            return File.ReadAllText(tokenPath).Trim();
        }

        var token = Convert.ToBase64String(RandomNumberGenerator.GetBytes(32));
        File.WriteAllText(tokenPath, token);
        return token;
    }
}
