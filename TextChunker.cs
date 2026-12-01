namespace DocRagAPI;

public static class TextChunker
{
    public static IReadOnlyList<string> ChunkText(
        string text,
        int maxChunkSize = 400,
        int overlap = 60)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return Array.Empty<string>();
        }

        if (maxChunkSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxChunkSize), "maxChunkSize must be greater than zero.");
        }

        if (overlap < 0 || overlap >= maxChunkSize)
        {
            throw new ArgumentOutOfRangeException(nameof(overlap), "overlap must be >= 0 and < maxChunkSize.");
        }

        var normalized = text.Replace("\r\n", "\n").Trim();
        if (normalized.Length <= maxChunkSize)
        {
            return new[] { normalized };
        }

        var chunks = new List<string>();
        int start = 0;
        int step = maxChunkSize - overlap;

        while (start < normalized.Length)
        {
            int length = Math.Min(maxChunkSize, normalized.Length - start);
            int end = start + length;

            if (end < normalized.Length)
            {
                int lastBreak = normalized.LastIndexOfAny(new[] { '\n', ' ' }, end - 1, Math.Min(length, 80));
                if (lastBreak > start + (maxChunkSize / 2))
                {
                    end = lastBreak;
                }
            }

            var slice = normalized[start..end].Trim();
            if (!string.IsNullOrEmpty(slice))
            {
                chunks.Add(slice);
            }

            if (end >= normalized.Length)
            {
                break;
            }

            start = Math.Max(start + 1, end - overlap);
            if (start >= normalized.Length || (chunks.Count > 0 && start <= end - maxChunkSize))
            {
                start += step;
            }
        }

        return chunks;
    }
}