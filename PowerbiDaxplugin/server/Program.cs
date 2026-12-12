using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Security.Cryptography;
using System.Text.Json.Serialization;
using Microsoft.AspNetCore.Http.Json;
using PowerbiDaxPlugin.Server.Models;
using PowerbiDaxPlugin.Server.Services;

if (args.Length == 3 && args[0] == "--register-model")
{
    await RegisterModelFromExternalTool(args[1], args[2]);
    return;
}

var builder = WebApplication.CreateBuilder(args);
builder.WebHost.ConfigureKestrel(options =>
{
    options.Limits.MaxRequestBodySize = 1_000_000;
    options.ListenLocalhost(7443, listenOptions => listenOptions.UseHttps());
});
builder.Services.ConfigureHttpJsonOptions(options =>
{
    options.SerializerOptions.UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow;
});
builder.Services.AddSingleton<ModelRegistry>();
builder.Services.AddSingleton<TomModelService>();

var app = builder.Build();
var token = ConnectorTokenStore.GetOrCreate();
app.Use(async (context, next) =>
{
    if (!string.Equals(context.Request.Host.Value, "localhost:7443", StringComparison.OrdinalIgnoreCase))
    {
        context.Response.StatusCode = StatusCodes.Status400BadRequest;
        return;
    }

    if (context.Request.Path.StartsWithSegments("/api")
        && !string.Equals(context.Request.Path, "/api/config", StringComparison.OrdinalIgnoreCase))
    {
        var authorization = context.Request.Headers.Authorization.ToString();
        var expectedAuthorization = $"Bearer {token}";
        var origin = context.Request.Headers.Origin.ToString();
        if (!string.IsNullOrEmpty(origin)
            && !string.Equals(origin, "https://localhost:7443", StringComparison.OrdinalIgnoreCase))
        {
            context.Response.StatusCode = StatusCodes.Status403Forbidden;
            return;
        }

        if (!CryptographicEquals(authorization, expectedAuthorization))
        {
            context.Response.StatusCode = StatusCodes.Status401Unauthorized;
            return;
        }
    }

    await next();
});

app.UseDefaultFiles();
app.UseStaticFiles();

app.MapGet("/", () => Results.Redirect("/taskpane.html"));
app.MapGet("/api/config", (HttpContext context) =>
{
    context.Response.Headers.CacheControl = "no-store";
    return Results.Json(new
    {
        token,
        capabilities = new[]
        {
            "calculated-tables",
            "calculated-columns",
            "measures",
            "relationships",
            "descriptions",
            "format-strings",
            "display-folders",
            "visibility",
            "workbook-text-table-import"
        },
        unsupported = new[] { "hierarchies", "roles", "perspectives", "source-columns", "source-refresh" }
    });
});

app.MapGet("/api/health", () => Results.Ok(new { status = "ready" }));
app.MapGet("/api/models", (ModelRegistry registry) => Results.Ok(registry.List()));

app.MapPost("/api/model-sessions", (
    RegisterModelRequest request,
    ModelRegistry registry,
    TomModelService tom) =>
{
    if (string.IsNullOrWhiteSpace(request.Server) || string.IsNullOrWhiteSpace(request.Database))
    {
        return Results.BadRequest(new { message = "A Power BI Desktop server and database are required." });
    }

    try
    {
        var displayName = tom.Inspect(request.Server.Trim(), request.Database.Trim());
        return Results.Ok(registry.Register(request.Server.Trim(), request.Database.Trim(), displayName));
    }
    catch (ModelConnectorException exception)
    {
        return Results.Problem(
            detail: exception.Message,
            statusCode: StatusCodes.Status503ServiceUnavailable,
            title: "Power BI Desktop model registration failed");
    }
});

app.MapPost("/api/validate", (
    ApplyRequest request,
    ModelRegistry registry,
    TomModelService tom) =>
{
    if (!registry.TryGet(request.TargetId, out var target) || target is null)
    {
        return Results.NotFound(new { message = "Select a model registered from Power BI Desktop." });
    }

    try
    {
        var result = tom.Validate(target, request.Changes);
        return Results.Ok(result);
    }
    catch (ModelConnectorException exception)
    {
        return Results.Problem(
            detail: exception.Message,
            statusCode: StatusCodes.Status503ServiceUnavailable,
            title: "Model validation failed");
    }
});

app.MapPost("/api/apply", (
    ApplyRequest request,
    ModelRegistry registry,
    TomModelService tom) =>
{
    if (!registry.TryGet(request.TargetId, out var target) || target is null)
    {
        return Results.NotFound(new { message = "Select a model registered from Power BI Desktop." });
    }

    try
    {
        var result = tom.Apply(target, request.Changes);
        return Results.Ok(result);
    }
    catch (ModelConnectorException exception)
    {
        return Results.Problem(
            detail: exception.Message,
            statusCode: exception.Outcome == "not-applied"
                ? StatusCodes.Status400BadRequest
                : StatusCodes.Status503ServiceUnavailable,
            title: "Power BI Desktop did not confirm the requested model changes",
            extensions: new Dictionary<string, object?> { ["outcome"] = exception.Outcome });
    }
});

app.Run();

static bool CryptographicEquals(string actual, string expected)
{
    var actualBytes = Encoding.UTF8.GetBytes(actual);
    var expectedBytes = Encoding.UTF8.GetBytes(expected);
    return actualBytes.Length == expectedBytes.Length
        && CryptographicOperations.FixedTimeEquals(actualBytes, expectedBytes);
}

static async Task RegisterModelFromExternalTool(string server, string database)
{
    var token = ConnectorTokenStore.GetOrCreate();
    using var client = new HttpClient(new HttpClientHandler { UseProxy = false });
    using var request = new HttpRequestMessage(HttpMethod.Post, "https://localhost:7443/api/model-sessions")
    {
        Content = JsonContent.Create(new RegisterModelRequest { Server = server, Database = database })
    };
    request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);

    try
    {
        using var response = await client.SendAsync(request);
        if (!response.IsSuccessStatusCode)
        {
            var detail = await response.Content.ReadAsStringAsync();
            Console.Error.WriteLine(
                $"Could not register this Power BI Desktop model ({(int)response.StatusCode}). Start the local connector first. {detail}");
            Environment.ExitCode = 1;
        }
    }
    catch (HttpRequestException exception)
    {
        Console.Error.WriteLine(
            $"Could not reach the local connector. Start it with start-plugin.bat, then register the model again. {exception.Message}");
        Environment.ExitCode = 1;
    }
}

public partial class Program;
