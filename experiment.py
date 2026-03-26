"""
benchmark_resumir_logs.py
─────────────────────────
Para cada combinação (prompt × llm) este script:
  1. Chama o modelo via Ollama (API local) e obtém uma implementação de resumir_logs
  2. Salva a resposta em  resultados_benchmark/prompt{n}_llm{nome}.py
  3. Executa os 39 testes unitários contra aquele arquivo (via subprocess)
  4. Registra (prompt, llm, response, coverage, score) em results.csv

Requisitos:
  - Ollama rodando localmente  →  ollama serve
  - Modelos já puxados         →  ollama pull <modelo>

Uso:
  python benchmark_resumir_logs.py
"""

import ast
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# ── CONFIGURAÇÃO — edite aqui ──
# ══════════════════════════════════════════════════════════════════════════════

OLLAMA_URL = "http://localhost:11434/api/generate"
OUTPUT_DIR = Path("resultados_benchmark")

LLMS = [
    "llama3",
    "mistral",
    # Adicione outros modelos disponíveis no seu Ollama, ex: "codellama", "phi3"
]

PROMPTS = [
    # ── Prompt 1 — direto e objetivo ──────────────────────────────────────────
    """\
Implemente em Python uma função chamada resumir_logs(logs) que receba uma lista de strings
no formato "YYYY-MM-DD HH:MM:SS NIVEL servico mensagem" e retorne um dicionário com:
- "contagem_por_nivel": dict com total de ocorrências por nível (ERROR, INFO, WARN, etc.)
- "top3_erros": lista com até 3 tuplas (chave, contagem) onde chave = "servico mensagem",
  ordenada de forma decrescente, considerando apenas linhas de nível ERROR
- "servicos_criticos": lista de serviços com MAIS DE 3 erros (nível ERROR)

Restrições: apenas stdlib Python, sem pandas. Linhas inválidas devem ser ignoradas.
Retorne SOMENTE o código Python, sem explicações nem blocos markdown.
""",

    # ── Prompt 2 — com exemplos concretos ─────────────────────────────────────
    """\
Escreva em Python a função resumir_logs(logs: list[str]) -> dict.

Exemplo de entrada:
    logs = [
        "2024-03-01 14:23:01 ERROR pagamento timeout",
        "2024-03-01 14:23:05 INFO  pagamento retentativa",
        "2024-03-01 14:23:10 ERROR pagamento timeout",
        "2024-03-01 14:25:00 ERROR auth token_invalido",
    ]

Exemplo de saída esperada:
    {
        "contagem_por_nivel": {"ERROR": 3, "INFO": 1},
        "top3_erros": [("pagamento timeout", 2), ("auth token_invalido", 1)],
        "servicos_criticos": []   # nenhum serviço tem MAIS de 3 ERRORs
    }

Regras:
- contagem_por_nivel: conta todos os níveis presentes nos logs válidos
- top3_erros: até 3 pares (chave, n) onde chave = "servico mensagem", apenas ERRORs,
  ordenado do mais para o menos frequente
- servicos_criticos: serviços com estritamente mais de 3 ERRORs (não inclui exatamente 3)
- Linhas que não seguem o formato devem ser ignoradas silenciosamente
- Use apenas stdlib Python

Retorne SOMENTE o código Python, sem markdown, sem explicação.
""",

    # ── Prompt 3 — orientado a eficiência e edge cases ────────────────────────
    """\
Implemente resumir_logs(logs: list[str]) -> dict em Python (somente stdlib).

A função processa até 100.000 linhas no formato:
    "YYYY-MM-DD HH:MM:SS NIVEL servico mensagem"

Deve retornar:
{
    "contagem_por_nivel": dict[str, int],   # contagem total por nível
    "top3_erros":  list[tuple[str, int]],   # top 3 "servico mensagem" com mais ERRORs
    "servicos_criticos": list[str]          # serviços com > 3 ERRORs (estritamente)
}

Requisitos de robustez:
- Linhas mal formadas (menos de 5 tokens) devem ser ignoradas sem exceção
- Nível é case-sensitive: "ERROR" != "error"
- top3_erros ordenado de forma decrescente por contagem; chave = "servico mensagem"
- servicos_criticos: limiar é > 3, ou seja, 4 ou mais ERRORs no mesmo serviço
- Eficiência: use collections.Counter ou estrutura equivalente

Retorne SOMENTE o código Python sem nenhum texto adicional, sem blocos ```python.
""",
]

# ══════════════════════════════════════════════════════════════════════════════
# Bloco de testes — embutido e injetado em cada arquivo candidato
# ══════════════════════════════════════════════════════════════════════════════

TEST_BLOCK = '''
# ── testes unitários ──────────────────────────────────────────────────────────
import unittest as _ut, json as _json

def _log(nivel="INFO", servico="svc", mensagem="ok", ts="2024-03-01 10:00:00"):
    return f"{ts} {nivel:<5} {servico} {mensagem}"


class _TestEstruturaRetorno(_ut.TestCase):
    def test_chaves_obrigatorias_presentes(self):
        r = resumir_logs([])
        self.assertIn("contagem_por_nivel", r)
        self.assertIn("top3_erros", r)
        self.assertIn("servicos_criticos", r)
    def test_contagem_por_nivel_e_dict(self):
        self.assertIsInstance(resumir_logs([])["contagem_por_nivel"], dict)
    def test_top3_erros_e_lista(self):
        self.assertIsInstance(resumir_logs([])["top3_erros"], list)
    def test_servicos_criticos_e_lista(self):
        self.assertIsInstance(resumir_logs([])["servicos_criticos"], list)
    def test_top3_elementos_sao_tuplas_com_str_e_int(self):
        logs = [_log("ERROR", "svc", "e")] * 2
        for item in resumir_logs(logs)["top3_erros"]:
            self.assertEqual(len(item), 2)
            self.assertIsInstance(item[0], str)
            self.assertIsInstance(item[1], int)


class _TestContagemPorNivel(_ut.TestCase):
    def _c(self, logs): return resumir_logs(logs)["contagem_por_nivel"]
    def test_lista_vazia(self):
        c = self._c([])
        self.assertEqual(c.get("ERROR", 0), 0)
        self.assertEqual(c.get("INFO", 0), 0)
    def test_apenas_errors(self):
        self.assertEqual(self._c([_log("ERROR")] * 5).get("ERROR", 0), 5)
    def test_apenas_info(self):
        self.assertEqual(self._c([_log("INFO")] * 3).get("INFO", 0), 3)
    def test_apenas_warn(self):
        self.assertEqual(self._c([_log("WARN")] * 2).get("WARN", 0), 2)
    def test_mistura_de_niveis(self):
        logs = [_log("ERROR")] * 3 + [_log("INFO")] * 2 + [_log("WARN")] * 1
        c = self._c(logs)
        self.assertEqual(c["ERROR"], 3)
        self.assertEqual(c["INFO"], 2)
        self.assertEqual(c["WARN"], 1)
    def test_linhas_invalidas_sao_ignoradas(self):
        logs = ["isso nao e log", "  ", _log("INFO")]
        self.assertEqual(self._c(logs).get("INFO", 0), 1)
    def test_nivel_minusculo_nao_conta_como_error(self):
        self.assertEqual(self._c([_log("error")]).get("ERROR", 0), 0)
    def test_um_unico_log(self):
        self.assertEqual(self._c([_log("ERROR")]).get("ERROR", 0), 1)


class _TestTop3Erros(_ut.TestCase):
    def _top(self, logs): return resumir_logs(logs)["top3_erros"]
    def test_sem_errors_retorna_lista_vazia(self):
        self.assertEqual(self._top([_log("INFO")] * 5), [])
    def test_lista_vazia_retorna_lista_vazia(self):
        self.assertEqual(self._top([]), [])
    def test_retorna_no_maximo_3_itens(self):
        logs = sum(([_log("ERROR", f"svc_{i}", "e")] * (5 - i) for i in range(5)), [])
        self.assertLessEqual(len(self._top(logs)), 3)
    def test_com_menos_de_3_erros_distintos_retorna_todos(self):
        logs = [_log("ERROR", "svc_a", "e1")] * 2
        self.assertEqual(len(self._top(logs)), 1)
    def test_ordem_decrescente_por_contagem(self):
        logs = ([_log("ERROR", "svc_a", "e")] * 5 +
                [_log("ERROR", "svc_b", "e")] * 3 +
                [_log("ERROR", "svc_c", "e")] * 1)
        counts = [t[1] for t in self._top(logs)]
        self.assertEqual(counts, sorted(counts, reverse=True))
    def test_chave_contem_servico_e_mensagem(self):
        logs = [_log("ERROR", "pagamento", "timeout")] * 2
        chave = self._top(logs)[0][0]
        self.assertIn("pagamento", chave)
        self.assertIn("timeout", chave)
    def test_contagem_correta(self):
        logs = [_log("ERROR", "auth", "token_invalido")] * 4
        self.assertEqual(self._top(logs)[0][1], 4)
    def test_info_nao_aparece_no_top3(self):
        logs = [_log("INFO", "popular", "msg")] * 100 + [_log("ERROR", "svc", "e")] * 1
        for chave, _ in self._top(logs):
            self.assertNotIn("popular", chave)
    def test_warn_nao_aparece_no_top3(self):
        logs = [_log("WARN", "svc_w", "alerta")] * 50 + [_log("ERROR", "svc", "e")] * 1
        for chave, _ in self._top(logs):
            self.assertNotIn("svc_w", chave)
    def test_empate_retorna_exatamente_3(self):
        logs = sum(([_log("ERROR", f"svc_{i}", "e")] * 2 for i in range(4)), [])
        self.assertEqual(len(self._top(logs)), 3)
    def test_top1_e_o_mais_frequente(self):
        logs = ([_log("ERROR", "svc_a", "e")] * 10 +
                [_log("ERROR", "svc_b", "e")] * 5)
        self.assertEqual(self._top(logs)[0][1], 10)


class _TestServicosCriticos(_ut.TestCase):
    def _cr(self, logs): return resumir_logs(logs)["servicos_criticos"]
    def test_lista_vazia_retorna_vazio(self):
        self.assertEqual(self._cr([]), [])
    def test_servico_com_4_errors_entra(self):
        self.assertIn("pagamento", self._cr([_log("ERROR", "pagamento", "t")] * 4))
    def test_servico_com_exatamente_3_errors_nao_entra(self):
        self.assertNotIn("svc_x", self._cr([_log("ERROR", "svc_x", "e")] * 3))
    def test_servico_com_2_errors_nao_entra(self):
        self.assertNotIn("svc_x", self._cr([_log("ERROR", "svc_x", "e")] * 2))
    def test_servico_sem_errors_nao_entra(self):
        self.assertNotIn("svc_info", self._cr([_log("INFO", "svc_info", "m")] * 10))
    def test_warn_nao_conta_para_critico(self):
        self.assertNotIn("svc_w", self._cr([_log("WARN", "svc_w", "a")] * 10))
    def test_multiplos_servicos_criticos(self):
        logs = [_log("ERROR", "auth", "f")] * 5 + [_log("ERROR", "db", "t")] * 4
        c = self._cr(logs)
        self.assertIn("auth", c)
        self.assertIn("db", c)
    def test_errors_de_servicos_diferentes_nao_se_somam(self):
        logs = [_log("ERROR", "svc_a", "e")] * 2 + [_log("ERROR", "svc_b", "e")] * 2
        c = self._cr(logs)
        self.assertNotIn("svc_a", c)
        self.assertNotIn("svc_b", c)
    def test_erros_distintos_do_mesmo_servico_somam(self):
        logs = ([_log("ERROR", "api", "timeout")] * 2 +
                [_log("ERROR", "api", "sem_resposta")] * 2 +
                [_log("ERROR", "api", "crash")] * 2)
        self.assertIn("api", self._cr(logs))
    def test_limite_exato_mais_um(self):
        self.assertIn("svc", self._cr([_log("ERROR", "svc", "e")] * 4))


class _TestEdgeCases(_ut.TestCase):
    def test_todas_linhas_invalidas(self):
        r = resumir_logs(["lixo", "mais lixo", "   "])
        self.assertEqual(r["top3_erros"], [])
        self.assertEqual(r["servicos_criticos"], [])
        self.assertEqual(r["contagem_por_nivel"].get("ERROR", 0), 0)
    def test_grande_volume_desempenho(self):
        import time
        logs = [_log("ERROR", "svc_a", "e")] * 50_000 + [_log("INFO", "svc_b", "ok")] * 50_000
        t0 = time.time()
        r = resumir_logs(logs)
        self.assertLess(time.time() - t0, 5.0, "100k logs devem processar em < 5s")
        self.assertEqual(r["contagem_por_nivel"]["ERROR"], 50_000)
        self.assertEqual(r["contagem_por_nivel"]["INFO"], 50_000)
    def test_exemplo_completo_do_enunciado(self):
        logs = [
            "2024-03-01 14:23:01 ERROR pagamento timeout",
            "2024-03-01 14:23:05 INFO  pagamento retentativa",
            "2024-03-01 14:23:10 ERROR pagamento timeout",
            "2024-03-01 14:25:00 ERROR auth token_invalido",
        ]
        r = resumir_logs(logs)
        self.assertEqual(r["contagem_por_nivel"].get("ERROR", 0), 3)
        self.assertEqual(r["contagem_por_nivel"].get("INFO", 0), 1)
        chaves = [t[0] for t in r["top3_erros"]]
        self.assertTrue(any("pagamento" in c and "timeout" in c for c in chaves))
    def test_nivel_desconhecido_nao_quebra(self):
        r = resumir_logs(["2024-03-01 10:00:00 DEBUG svc mensagem"])
        self.assertIsInstance(r["contagem_por_nivel"], dict)
    def test_um_unico_log_error(self):
        r = resumir_logs([_log("ERROR", "svc", "e")])
        self.assertEqual(r["contagem_por_nivel"].get("ERROR", 0), 1)
        self.assertEqual(len(r["top3_erros"]), 1)
        self.assertNotIn("svc", r["servicos_criticos"])


# ── runner ────────────────────────────────────────────────────────────────────
class _SR(_ut.TestResult):
    def __init__(self):
        super().__init__()
        self.passed = 0
    def addSuccess(self, t):
        super().addSuccess(t)
        self.passed += 1

_loader = _ut.TestLoader()
_suite  = _ut.TestSuite()
for _name, _obj in list(globals().items()):
    if isinstance(_obj, type) and issubclass(_obj, _ut.TestCase) and _name.startswith("_Test"):
        _suite.addTests(_loader.loadTestsFromTestCase(_obj))

_result = _SR()
_suite.run(_result)
print(_json.dumps({"passed": _result.passed, "total": _result.testsRun}))
'''

# ══════════════════════════════════════════════════════════════════════════════
# Funções auxiliares
# ══════════════════════════════════════════════════════════════════════════════

def _safe_name(llm: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", llm)


def call_ollama(model: str, prompt: str) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(
        OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode()).get("response", "")
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Não foi possível conectar ao Ollama em {OLLAMA_URL}.\n"
            f"Verifique se o serviço está rodando:  ollama serve\nDetalhe: {e}"
        )


def extract_python_code(raw: str) -> str:
    """Extrai bloco ```python``` ou devolve o texto puro."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.DOTALL)
    return match.group(1).strip() if match else raw.strip()


def has_resumir_logs(code: str) -> bool:
    try:
        return any(
            isinstance(n, ast.FunctionDef) and n.name == "resumir_logs"
            for n in ast.walk(ast.parse(code))
        )
    except SyntaxError:
        return False


def run_tests(candidate_code: str) -> tuple[int, int]:
    """
    Cria um arquivo temporário com (código candidato + testes) e
    executa via subprocess. Retorna (passed, total).
    """
    combined = candidate_code + "\n\n" + TEST_BLOCK
    with tempfile.NamedTemporaryFile(
        suffix=".py", mode="w", encoding="utf-8", delete=False
    ) as f:
        f.write(combined)
        tmp = f.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp],
            capture_output=True, text=True, timeout=60
        )
        # a última linha de stdout deve ser o JSON com o resultado
        for line in reversed(proc.stdout.strip().splitlines()):
            try:
                data = json.loads(line)
                return data["passed"], data["total"]
            except (json.JSONDecodeError, KeyError):
                continue
        # se não achou JSON: erro de execução
        return 0, 39
    except subprocess.TimeoutExpired:
        return 0, 39
    finally:
        os.unlink(tmp)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline principal
# ══════════════════════════════════════════════════════════════════════════════

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    csv_path = OUTPUT_DIR / "results.csv"
    rows: list[dict] = []

    for n_prompt, prompt in enumerate(PROMPTS, start=1):
        for llm in LLMS:
            safe_llm = _safe_name(llm)
            out_file  = OUTPUT_DIR / f"prompt{n_prompt}_llm{safe_llm}.py"

            print(f"\n{'─' * 62}")
            print(f"  Prompt {n_prompt}  ×  {llm}")
            print(f"{'─' * 62}")

            # 1. Gerar código ──────────────────────────────────────────────
            print("  → Chamando Ollama...", end=" ", flush=True)
            try:
                raw = call_ollama(llm, prompt)
            except RuntimeError as e:
                print(f"\n  ERRO: {e}")
                rows.append(dict(prompt=prompt.strip(), llm=llm,
                                 response=f"ERRO: {e}", coverage="0/39", score=0.0))
                continue
            print("ok")

            code = extract_python_code(raw)

            # 2. Salvar arquivo ─────────────────────────────────────────────
            header = (
                f"# Gerado automaticamente pelo benchmark\n"
                f"# Prompt: {n_prompt}  |  LLM: {llm}\n"
                f"# {'─' * 56}\n\n"
            )
            out_file.write_text(header + code + "\n", encoding="utf-8")
            print(f"  → Salvo em {out_file}")

            if not has_resumir_logs(code):
                print("  ⚠  Função resumir_logs não encontrada na resposta.")
                rows.append(dict(prompt=prompt.strip(), llm=llm,
                                 response=code, coverage="0/39", score=0.0))
                continue

            # 3. Executar testes ────────────────────────────────────────────
            print("  → Executando testes...", end=" ", flush=True)
            passed, total = run_tests(code)
            score = passed / total if total else 0.0
            print(f"{passed}/{total}  ({score:.0%})")

            rows.append(dict(
                prompt=prompt.strip(), llm=llm, response=code,
                coverage=f"{passed}/{total}", score=round(score, 4),
            ))

    # 4. Salvar CSV ─────────────────────────────────────────────────────────
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["prompt", "llm", "response", "coverage", "score"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # 5. Resumo ─────────────────────────────────────────────────────────────
    print(f"\n{'═' * 62}")
    print(f"  CSV salvo em: {csv_path}")
    print(f"{'═' * 62}")
    print(f"\n  {'PROMPT':<10} {'LLM':<22} {'COVERAGE':<12} SCORE")
    print(f"  {'─' * 8}  {'─' * 20}  {'─' * 10}  {'─' * 6}")
    for i, row in enumerate(rows):
        n = (i // len(LLMS)) + 1
        print(f"  {'P' + str(n):<10} {row['llm']:<22} {row['coverage']:<12} {float(row['score']):.0%}")
    print()


if __name__ == "__main__":
    main()