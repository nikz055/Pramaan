from pramaan.text import chunk, clean, paragraphs

PAPER = r"""\section{Introduction}
Semantic matching matters \cite{voorhees1999trec}. See Table \ref{tab:1}. % a comment

\begin{table}
\begin{tabular}{cc} 0.785 & 0.701 \end{tabular}
\caption{Accuracy}\label{tab:1}
\end{table}

Second paragraph of the introduction.

\subsection{Knowledge Gate}
The gate is $g = \sigma(Wx)$.\footnote{See appendix.}
"""


def test_clean_removes_tables_comments_and_citations_but_keeps_math():
    out = clean(PAPER)
    assert "0.785" not in out and "tabular" not in out
    assert "a comment" not in out
    assert "[cite]" in out and "[ref]" in out
    assert r"$g = \sigma(Wx)$" in out
    assert "(See appendix.)" in out


def test_paragraphs_keep_their_section():
    paras = list(paragraphs(PAPER))
    assert paras[0][0] == "Introduction"
    assert paras[-1] == ("Knowledge Gate", r"The gate is $g = \sigma(Wx)$. (See appendix.)")


def test_chunks_do_not_cross_sections():
    chunks = chunk("p1", PAPER, min_words=1000, max_words=2000)
    assert [c.section for c in chunks] == ["Introduction", "Knowledge Gate"]
    assert chunks[0].chunk_id == "p1:t0" and "Second paragraph" in chunks[0].text


def test_bare_tabular_is_removed_and_unsectioned_text_is_body():
    out = list(paragraphs(r"Results: \begin{tabular}{cc} 0.9 & 0.8 \end{tabular} as shown."))
    assert out == [("Body", "Results: as shown.")]


def test_long_text_is_split_near_max_words():
    long = "\\section{A}\n" + "\n\n".join("word " * 100 for _ in range(5))
    chunks = chunk("p", long, min_words=60, max_words=220)
    assert len(chunks) == 5
    assert all(len(c.text.split()) <= 220 for c in chunks)
