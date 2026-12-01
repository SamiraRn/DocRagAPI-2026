using System.Text;
using DocRagAPI;
using Microsoft.Extensions.AI;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;

#pragma warning disable SKEXP0010

var builder = WebApplication.CreateBuilder(args);

const string ollamaEndpoint = "http://localhost:11434/v1";
const string chatModelId = "llama3.2:3b";
const string embeddingModelId = "nomic-embed-text";

builder.Services.AddSingleton<Kernel>(_ =>
{
    var httpClient = new HttpClient
    {
        BaseAddress = new Uri(ollamaEndpoint)
    };

    var kernelBuilder = Kernel.CreateBuilder();
    kernelBuilder.AddOpenAIChatCompletion(
        modelId: chatModelId,
        apiKey: "ollama-local",
        httpClient: httpClient);

    kernelBuilder.AddOpenAIEmbeddingGenerator(
        modelId: embeddingModelId,
        apiKey: "ollama-local",
        httpClient: httpClient);

    return kernelBuilder.Build();
});

builder.Services.AddSingleton<VectorStoreService>(sp =>
{
    var kernel = sp.GetRequiredService<Kernel>();
    var env = sp.GetRequiredService<IWebHostEnvironment>();
    var embeddingGenerator = kernel.GetRequiredService<IEmbeddingGenerator<string, Embedding<float>>>();
    var indexPath = Path.Combine(env.ContentRootPath, "data", "vector-index.json");
    return new VectorStoreService(embeddingGenerator, indexPath);
});

var app = builder.Build();

app.MapGet("/api/health", (VectorStoreService store) => Results.Ok(new
{
    status = "ok",
    chatModel = chatModelId,
    embeddingModel = embeddingModelId,
    indexedChunks = store.ChunkCount
}));

app.MapPost("/api/documents", async (
    IngestRequest request,
    VectorStoreService store,
    CancellationToken ct) =>
{
    if (string.IsNullOrWhiteSpace(request.SourceName) || string.IsNullOrWhiteSpace(request.Text))
    {
        return Results.BadRequest(new { error = "Both sourceName and text are required." });
    }

    var createdChunks = await store.IngestDocumentAsync(request.SourceName.Trim(), request.Text, ct);
    return Results.Ok(new
    {
        sourceName = request.SourceName.Trim(),
        chunksIndexed = createdChunks,
        totalChunksInStore = store.ChunkCount
    });
});

app.MapPost("/api/ask", async (
    AskRequest request,
    VectorStoreService store,
    Kernel kernel,
    CancellationToken ct) =>
{
    if (string.IsNullOrWhiteSpace(request.Question))
    {
        return Results.BadRequest(new { error = "Question cannot be empty." });
    }

    var matches = await store.SearchAsync(request.Question, request.TopK, ct);
    if (matches.Count == 0)
    {
        return Results.Ok(new AskResponse(
            Answer: "No documents have been indexed yet. Please add documents via POST /api/documents first.",
            Citations: Array.Empty<CitationItem>()));
    }

    var contextBuilder = new StringBuilder();
    var citations = new List<CitationItem>();

    for (int i = 0; i < matches.Count; i++)
    {
        var (chunk, sim) = matches[i];
        contextBuilder.AppendLine($"[Source {i + 1}: {chunk.SourceName}, Chunk {chunk.ChunkIndex}]");
        contextBuilder.AppendLine(chunk.Text);
        contextBuilder.AppendLine();

        var excerpt = chunk.Text.Length <= 140
            ? chunk.Text
            : chunk.Text[..140] + "...";

        citations.Add(new CitationItem(
            SourceName: chunk.SourceName,
            ChunkIndex: chunk.ChunkIndex,
            CosineSimilarity: Math.Round(sim, 4),
            Excerpt: excerpt));
    }

    var chatService = kernel.GetRequiredService<IChatCompletionService>();
    var history = new ChatHistory();
    history.AddSystemMessage(
        "You are a factual document Q&A assistant. Answer ONLY using the provided context excerpts. " +
        "If the context does not contain enough information to answer, state clearly that the provided documents do not contain the answer. " +
        "Do not invent facts or use outside knowledge. Mention the source name when answering.");

    history.AddUserMessage(
        $"Context:\n{contextBuilder}\n\nQuestion: {request.Question}");

    var result = await chatService.GetChatMessageContentAsync(history, cancellationToken: ct);

    return Results.Ok(new AskResponse(
        Answer: result.Content ?? string.Empty,
        Citations: citations));
});

app.Run();