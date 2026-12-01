using DocRagAPI;
using Microsoft.Extensions.AI;
using Xunit;

namespace DocRagAPI.Tests;

public sealed class RagTests
{
    [Fact]
    public void ChunkText_EmptyOrWhitespace_ReturnsEmpty()
    {
        Assert.Empty(TextChunker.ChunkText(""));
        Assert.Empty(TextChunker.ChunkText("   \n\t  "));
    }

    [Fact]
    public void ChunkText_LongText_ProducesMultipleChunks()
    {
        var text = string.Join(" ", Enumerable.Repeat(
            "Semantic Kernel and retrieval-augmented generation support grounded responses with citations.",
            15));

        var chunks = TextChunker.ChunkText(text, maxChunkSize: 180, overlap: 30);

        Assert.True(chunks.Count > 1);
        Assert.All(chunks, c => Assert.True(c.Length <= 180));
    }

    [Fact]
    public void ChunkText_InvalidParameters_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            TextChunker.ChunkText("sample text", maxChunkSize: 0, overlap: 0));

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            TextChunker.ChunkText("sample text", maxChunkSize: 100, overlap: 100));
    }

    [Fact]
    public void CosineSimilarity_IdenticalAndOrthogonalVectors_ExpectedValues()
    {
        float[] a = [1f, 2f, 3f];
        float[] b = [1f, 2f, 3f];
        float[] ortho = [-2f, 1f, 0f];

        var simIdentical = VectorStoreService.CosineSimilarity(a, b);
        var simOrtho = VectorStoreService.CosineSimilarity(a, ortho);

        Assert.InRange(simIdentical, 0.9999, 1.0001);
        Assert.InRange(simOrtho, -0.0001, 0.0001);
    }

    [Fact]
    public void CosineSimilarity_ZeroVectorOrMismatch_ReturnsNaN()
    {
        float[] zero = [0f, 0f, 0f];
        float[] nonZero = [1f, 0f, 0f];
        float[] shorter = [1f, 2f];

        Assert.True(double.IsNaN(VectorStoreService.CosineSimilarity(zero, nonZero)));
        Assert.True(double.IsNaN(VectorStoreService.CosineSimilarity(nonZero, shorter)));
    }

    [Fact]
    public async Task VectorStoreService_IngestSearchAndPersistToDisk_Works()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "DocRagTests_" + Guid.NewGuid().ToString("N"));
        var indexPath = Path.Combine(tempDir, "vector-index.json");

        try
        {
            var fakeGenerator = new FakeEmbeddingGenerator();
            var store1 = new VectorStoreService(fakeGenerator, indexPath);

            var added = await store1.IngestDocumentAsync(
                "policy.md",
                "Auditability logs and human oversight are required before high-risk AI deployment.");

            Assert.True(added >= 1);
            Assert.True(File.Exists(indexPath));

            var store2 = new VectorStoreService(fakeGenerator, indexPath);
            Assert.Equal(store1.ChunkCount, store2.ChunkCount);

            var results = await store2.SearchAsync("auditability logs oversight", topK: 1);
            Assert.Single(results);
            Assert.Equal("policy.md", results[0].Chunk.SourceName);
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact]
    public async Task VectorStoreService_HighMinSimilarity_FiltersOutLowMatches()
    {
        var fakeGenerator = new FakeEmbeddingGenerator();
        var store = new VectorStoreService(fakeGenerator);

        await store.IngestDocumentAsync(
            "notes.txt",
            "Auditability logs and human oversight are required before deployment.");

        var filtered = await store.SearchAsync(
            query: "completely unrelated topic",
            topK: 3,
            minSimilarity: 0.99);

        Assert.Empty(filtered);
    }

    private sealed class FakeEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>
    {
        public EmbeddingGeneratorMetadata Metadata { get; } = new("FakeEmbeddingGenerator");

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            var list = new List<Embedding<float>>();
            foreach (var text in values)
            {
                var lower = text.ToLowerInvariant();
                float v0 = lower.Contains("audit") || lower.Contains("oversight") ? 1f : 0.1f;
                float v1 = lower.Contains("policy") || lower.Contains("deployment") ? 1f : 0.1f;
                float v2 = text.Length % 10 * 0.01f;
                list.Add(new Embedding<float>(new float[] { v0, v1, v2 }));
            }

            return Task.FromResult(new GeneratedEmbeddings<Embedding<float>>(list));
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose() { }
    }
}
