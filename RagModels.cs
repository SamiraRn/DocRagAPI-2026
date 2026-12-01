namespace DocRagAPI;

public sealed record IngestRequest(
    string SourceName,
    string Text);

public sealed record AskRequest(
    string Question,
    int TopK = 3);

public sealed record DocumentChunk(
    string ChunkId,
    string SourceName,
    int ChunkIndex,
    string Text,
    ReadOnlyMemory<float> Embedding);

public sealed record CitationItem(
    string SourceName,
    int ChunkIndex,
    double CosineSimilarity,
    string Excerpt);

public sealed record AskResponse(
    string Answer,
    IReadOnlyList<CitationItem> Citations);