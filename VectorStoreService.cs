using System.Text.Json;
using Microsoft.Extensions.AI;

namespace DocRagAPI;

public sealed class VectorStoreService
{
    private readonly IEmbeddingGenerator<string, Embedding<float>> _embeddingGenerator;
    private readonly string? _indexFilePath;
    private readonly List<DocumentChunk> _chunks = new();
    private readonly object _lock = new();

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = false
    };

    public VectorStoreService(
        IEmbeddingGenerator<string, Embedding<float>> embeddingGenerator,
        string? indexFilePath = null)
    {
        _embeddingGenerator = embeddingGenerator;
        _indexFilePath = indexFilePath;

        if (!string.IsNullOrWhiteSpace(_indexFilePath))
        {
            LoadFromDisk();
        }
    }

    public int ChunkCount
    {
        get
        {
            lock (_lock)
            {
                return _chunks.Count;
            }
        }
    }

    public async Task<int> IngestDocumentAsync(
        string sourceName,
        string text,
        CancellationToken cancellationToken = default)
    {
        var rawChunks = TextChunker.ChunkText(text);
        if (rawChunks.Count == 0)
        {
            return 0;
        }

        var generated = await _embeddingGenerator.GenerateAsync(
            rawChunks.ToList(),
            cancellationToken: cancellationToken);

        lock (_lock)
        {
            for (int i = 0; i < rawChunks.Count; i++)
            {
                _chunks.Add(new DocumentChunk(
                    ChunkId: $"{sourceName}#chunk-{i}",
                    SourceName: sourceName,
                    ChunkIndex: i,
                    Text: rawChunks[i],
                    Embedding: generated[i].Vector));
            }

            if (!string.IsNullOrWhiteSpace(_indexFilePath))
            {
                SaveToDiskLocked();
            }
        }

        return rawChunks.Count;
    }

    public async Task<IReadOnlyList<(DocumentChunk Chunk, double Similarity)>> SearchAsync(
        string query,
        int topK = 3,
        CancellationToken cancellationToken = default)
    {
        List<DocumentChunk> snapshot;
        lock (_lock)
        {
            if (_chunks.Count == 0)
            {
                return Array.Empty<(DocumentChunk, double)>();
            }
            snapshot = _chunks.ToList();
        }

        var queryGenerated = await _embeddingGenerator.GenerateAsync(
            new[] { query },
            cancellationToken: cancellationToken);

        ReadOnlyMemory<float> queryEmbedding = queryGenerated[0].Vector;

        var scored = snapshot
            .Select(chunk => (
                Chunk: chunk,
                Similarity: CosineSimilarity(queryEmbedding.Span, chunk.Embedding.Span)))
            .Where(x => !double.IsNaN(x.Similarity))
            .OrderByDescending(x => x.Similarity)
            .Take(Math.Max(1, topK))
            .ToList();

        return scored;
    }

    public static double CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length == 0 || a.Length != b.Length)
        {
            return double.NaN;
        }

        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;

        for (int i = 0; i < a.Length; i++)
        {
            double va = a[i];
            double vb = b[i];
            dot += va * vb;
            normA += va * va;
            normB += vb * vb;
        }

        double denom = Math.Sqrt(normA) * Math.Sqrt(normB);
        if (denom <= 1e-12)
        {
            return double.NaN;
        }

        return dot / denom;
    }

    private void SaveToDiskLocked()
    {
        if (string.IsNullOrWhiteSpace(_indexFilePath))
        {
            return;
        }

        var directory = Path.GetDirectoryName(_indexFilePath);
        if (!string.IsNullOrWhiteSpace(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var payload = _chunks
            .Select(c => new PersistedChunk(
                c.ChunkId,
                c.SourceName,
                c.ChunkIndex,
                c.Text,
                c.Embedding.ToArray()))
            .ToList();

        var json = JsonSerializer.Serialize(payload, JsonOptions);
        var tempPath = _indexFilePath + ".tmp";
        File.WriteAllText(tempPath, json);
        File.Move(tempPath, _indexFilePath, overwrite: true);
    }

    private void LoadFromDisk()
    {
        if (string.IsNullOrWhiteSpace(_indexFilePath) || !File.Exists(_indexFilePath))
        {
            return;
        }

        try
        {
            var json = File.ReadAllText(_indexFilePath);
            if (string.IsNullOrWhiteSpace(json))
            {
                return;
            }

            var payload = JsonSerializer.Deserialize<List<PersistedChunk>>(json);
            if (payload is null)
            {
                return;
            }

            lock (_lock)
            {
                _chunks.Clear();
                foreach (var item in payload)
                {
                    _chunks.Add(new DocumentChunk(
                        item.ChunkId,
                        item.SourceName,
                        item.ChunkIndex,
                        item.Text,
                        new ReadOnlyMemory<float>(item.Embedding)));
                }
            }
        }
        catch (JsonException)
        {
            // اگر فایل ایندکس ناقص یا خراب باشد، سرویس بدون کرش بالا می‌آید
        }
    }

    private sealed record PersistedChunk(
        string ChunkId,
        string SourceName,
        int ChunkIndex,
        string Text,
        float[] Embedding);
}