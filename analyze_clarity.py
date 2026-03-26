"""
analyze_clarity.py
──────────────────
Lê o results.csv gerado pelo benchmark e acrescenta duas colunas:

  clarity  — medida de clareza DO PROMPT  (1 − variância semântica)
             Calculada uma vez por prompt, usando a similaridade cosseno
             entre os embeddings de TODAS as respostas geradas para ele.
             Valor entre 0 (ambíguo) e 1 (claro).

  score    — nota combinada POR RESPOSTA
             score = (clarity + coverage_pct) / 2
             onde coverage_pct = passed/total convertido para [0, 1].

Embedding:
  • Preferência: sentence-transformers  (semântico, recomendado)
  • Fallback automático: TF-IDF via scikit-learn  (sem GPU/download)

Uso:
    python analyze_clarity.py                        # lê/salva em ./resultados_benchmark/
    python analyze_clarity.py --csv outro/results.csv
    python analyze_clarity.py --backend tfidf        # forçar TF-IDF
"""

import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ── constantes ────────────────────────────────────────────────────────────────
DEFAULT_CSV   = Path("resultados_benchmark/results.csv")
SENTENCE_MODEL = "all-MiniLM-L6-v2"   # ~90 MB, rápido e bom para código
TOTAL_TESTS   = 39                     # total de testes do benchmark


# ══════════════════════════════════════════════════════════════════════════════
# Embeddings
# ══════════════════════════════════════════════════════════════════════════════

def _embed_sentence_transformers(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(SENTENCE_MODEL)
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def _embed_tfidf(texts: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer().fit_transform(texts).toarray()


def get_embedder(backend: str):
    """
    Retorna a função de embedding adequada.
    backend: 'auto' | 'sentence_transformers' | 'tfidf'
    """
    if backend == "tfidf":
        print("  [embedding] usando TF-IDF (scikit-learn)")
        return _embed_tfidf

    try:
        import sentence_transformers  # noqa: F401
        print(f"  [embedding] usando sentence-transformers ({SENTENCE_MODEL})")
        return _embed_sentence_transformers
    except ImportError:
        if backend == "sentence_transformers":
            sys.exit(
                "ERRO: sentence-transformers não instalado.\n"
                "  pip install sentence-transformers\n"
                "  ou use --backend tfidf"
            )
        print("  [embedding] sentence-transformers não encontrado → fallback TF-IDF")
        return _embed_tfidf


# ══════════════════════════════════════════════════════════════════════════════
# Métricas
# ══════════════════════════════════════════════════════════════════════════════

def semantic_variance(embeddings: np.ndarray) -> float:
    """
    Calcula a variância da similaridade cosseno entre todos os pares (i, j).
    Com apenas 1 texto, variância é 0 (sem ambiguidade a medir).
    """
    n = len(embeddings)
    if n < 2:
        return 0.0

    sims = [
        float(cosine_similarity([embeddings[i]], [embeddings[j]])[0][0])
        for i, j in combinations(range(n), 2)
    ]
    return float(np.var(sims))


def parse_coverage(cov_str: str) -> float:
    """'28/39' → 0.7179   |   qualquer coisa inválida → 0.0"""
    try:
        passed, total = cov_str.strip().split("/")
        t = int(total)
        return int(passed) / t if t > 0 else 0.0
    except Exception:
        return 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline principal
# ══════════════════════════════════════════════════════════════════════════════

def analyze(csv_path: Path, backend: str) -> Path:
    # ── 1. Ler CSV ────────────────────────────────────────────────────────────
    if not csv_path.exists():
        sys.exit(f"ERRO: arquivo não encontrado: {csv_path}")

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        sys.exit("ERRO: CSV vazio.")

    print(f"\n  Lendo {len(rows)} linhas de {csv_path}")

    # ── 2. Agrupar por prompt ─────────────────────────────────────────────────
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["prompt"]].append(row)

    n_prompts = len(groups)
    print(f"  {n_prompts} prompt(s) distintos encontrados")

    # ── 3. Carregar embedder ──────────────────────────────────────────────────
    embed = get_embedder(backend)

    # ── 4. Calcular clarity por prompt ───────────────────────────────────────
    clarity_map: dict[str, float] = {}

    for idx, (prompt, prompt_rows) in enumerate(groups.items(), 1):
        short = prompt[:60].replace("\n", " ") + ("…" if len(prompt) > 60 else "")
        print(f"\n  [{idx}/{n_prompts}] Prompt: \"{short}\"")
        print(f"    {len(prompt_rows)} resposta(s)")

        codes = [r["response"] for r in prompt_rows]

        # Embeddings
        embeddings = embed(codes)

        # Variância semântica
        var = semantic_variance(embeddings)
        clarity = round(1.0 - var, 6)

        print(f"    variância semântica : {var:.6f}")
        print(f"    clarity             : {clarity:.6f}")

        # Detalhe de similaridades (útil para debug)
        if len(codes) >= 2:
            _n = len(embeddings)
            _sims = [
                float(cosine_similarity([embeddings[i]], [embeddings[j]])[0][0])
                for i, j in combinations(range(_n), 2)
            ]
            _llms = [pr.get("llm", f"llm_{i}") for i, pr in enumerate(prompt_rows)]
            for (i, j), s in zip(combinations(range(_n), 2), _sims):
                print(f"      sim({_llms[i]}, {_llms[j]}) = {s:.4f}")

        clarity_map[prompt] = clarity

    # ── 5. Montar linhas atualizadas ──────────────────────────────────────────
    updated_rows = []
    for row in rows:
        clarity    = clarity_map[row["prompt"]]
        cov_pct    = parse_coverage(row["coverage"])
        score      = round((clarity + cov_pct) / 2, 6)

        updated_rows.append({
            **row,
            "clarity": clarity,
            "score":   score,
        })

    # ── 6. Salvar CSV atualizado ──────────────────────────────────────────────
    out_path = csv_path.parent / "results_with_clarity.csv"
    fieldnames = list(updated_rows[0].keys())

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    # ── 7. Resumo ─────────────────────────────────────────────────────────────
    sep = "═" * 64
    print(f"\n{sep}")
    print(f"  CSV salvo em: {out_path}")
    print(sep)
    print(f"\n  {'PROMPT':<6} {'LLM':<20} {'COVERAGE':<10} {'CLARITY':<10} {'SCORE'}")
    print(f"  {'─'*4}  {'─'*18}  {'─'*8}  {'─'*8}  {'─'*6}")

    for i, row in enumerate(updated_rows):
        # número do prompt (posição na ordem de aparição)
        prompt_idx = list(groups.keys()).index(row["prompt"]) + 1
        print(
            f"  P{prompt_idx:<5} "
            f"{row.get('llm','?'):<20} "
            f"{row['coverage']:<10} "
            f"{float(row['clarity']):<10.4f} "
            f"{float(row['score']):.4f}"
        )
    print()

    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Calcula clarity e score semântico a partir do results.csv do benchmark."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Caminho para o CSV do benchmark (padrão: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "sentence_transformers", "tfidf"],
        default="auto",
        help="Backend de embedding (padrão: auto → tenta sentence-transformers, cai para TF-IDF)",
    )
    args = parser.parse_args()
    analyze(args.csv, args.backend)


if __name__ == "__main__":
    main()