from app.chunking import chunk_text
from app.retrieve import Hit, reciprocal_rank_fusion


def test_chunking_respects_max_chars():
    text = "\n\n".join(["word " * 100] * 5)
    chunks = chunk_text(text, source="doc.md", max_chars=600)
    assert chunks and all(len(c.text) <= 600 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_rrf_rewards_agreement():
    a = [Hit("x", "s1", 0.9), Hit("y", "s2", 0.8)]
    b = [Hit("y", "s2", 0.7), Hit("z", "s3", 0.6)]
    fused = reciprocal_rank_fusion([a, b])
    assert fused[0].text == "y"  # appears in both rankings
