#!/usr/bin/env python3
"""Italian language purity, glitch, grammar, and grounded hallucination benchmark for Strata.

Measures 5 objective dimensions across 16 realistic Italian prompts (8 tech/agent prose + 4 grounded QA + 4 abstention traps):
  1. Non-Latin script leaks (CJK, Cyrillic, Arabic, Greek, fullwidth)
  2. Glued hybrid-word glitches (e.g. 'staiExecuting', 'diRefreshare')
  3. Stray English code-switches (non-loanword English tokens in Italian prose)
  4. Unrecognized / garbled / foreign words (neither Italian nor allowed IT terms)
  5. Grounded fact extraction accuracy + unanswerable-question abstention (anti-hallucination)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import urllib.request
from collections import Counter

from spellchecker import SpellChecker

NON_LATIN_RE = re.compile(
    r"[\u0370-\u03ff\u0400-\u04ff\u0600-\u06ff\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf"
    r"\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)
HYBRID_CAMEL_RE = re.compile(r"\b[a-zàèéìòù]{2,}[A-Z][a-zA-Z]{2,}\b")
CODE_BLOCK_RE = re.compile(r"```.*?```|`[^`\n]+`", re.S)
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")

KNOWN_CAMEL = {
    "macOS", "iOS", "iPadOS", "GitHub", "GitLab", "OpenAI", "PyTorch", "TensorFlow",
    "JavaScript", "TypeScript", "PostgreSQL", "MySQL", "MariaDB", "MongoDB", "SQLite",
    "FastAPI", "GraphQL", "cuBLAS", "cuDNN", "OpenWebUI", "LibreOffice", "NextCloud",
    "ProxmoxVE", "SystemD", "ChatGPT", "DeepSeek", "LlamaCpp", "vLLM", "OneAPI",
}

# Legitimate IT loanwords & domain terms commonly used in natural Italian tech writing
IT_ALLOWLIST = {
    "gpu", "vram", "ram", "cpu", "ssd", "hdd", "nvme", "pcie", "api", "rest", "http", "https",
    "ssh", "tls", "ssl", "dns", "tcp", "udp", "ip", "lan", "wan", "vpn", "url", "uri", "json",
    "yaml", "toml", "xml", "html", "css", "sql", "csv", "cli", "gui", "tui", "webui", "sdk",
    "linux", "debian", "ubuntu", "proxmox", "docker", "podman", "kubernetes", "systemd",
    "journald", "cgroup", "cgroups", "lxc", "kvm", "vm", "host", "guest", "root", "sudo",
    "kernel", "driver", "daemon", "service", "socket", "pipe", "thread", "threads", "process",
    "cache", "buffer", "swap", "page", "pages", "paginazione", "frammentazione", "allocazione",
    "token", "tokens", "prompt", "prompts", "context", "batch", "batching", "kv", "mtp", "moe",
    "llm", "llms", "ai", "ml", "gguf", "fp16", "bf16", "fp32", "int8", "int4", "q4", "q8",
    "quant", "quantizzazione", "dequantizzazione", "inference", "inferenza", "decode", "decoding",
    "prefill", "streaming", "throughput", "latency", "latenza", "overhead", "bottleneck",
    "trellis", "hadamard", "cuda", "rocm", "vulkan", "sycl", "nvidia", "pascal", "quadro",
    "server", "client", "endpoint", "proxy", "firewall", "backup", "snapshot", "snapshots",
    "restore", "rollback", "deploy", "deployment", "script", "config", "configurazione",
    "log", "logs", "logging", "debug", "debugging", "benchmark", "profile", "profilo", "setup",
    "update", "upgrade", "patch", "commit", "branch", "repo", "repository", "git", "pull",
    "push", "merge", "fork", "release", "build", "compile", "venv", "pip", "python", "bash",
    "shell", "cron", "job", "jobs", "worker", "workers", "queue", "timeout", "retry", "check",
    "status", "alert", "monitor", "monitoring", "telemetry", "metriche", "dashboard", "agent",
    "tool", "tools", "plugin", "workflow", "pipeline", "stack", "cluster", "nodo", "nodi",
    "storage", "pool", "raid", "zfs", "ext4", "btrfs", "nfs", "smb", "mount", "symlink",
    "hash", "sha256", "key", "keys", "bearer", "auth", "login", "user", "admin", "ok", "email",
    "mail", "chat", "bot", "file", "files", "folder", "path", "dir", "byte", "bytes", "kb",
    "mb", "gb", "tb", "kib", "mib", "gib", "tib", "ms", "ghz", "mhz", "watt", "wattora",
    "hardware", "software", "firmware", "bios", "uefi", "boot", "reboot", "shutdown", "crash",
    "bug", "fix", "hotfix", "test", "testing", "suite", "mock", "prod", "staging", "dev",
    "qwen", "strata", "hermes", "gyro", "tarsbot", "vllm", "llama", "ollama", "huggingface",
    # Common valid Italian inflections/compounds missing from pyspellchecker's 120k list
    "cos", "po", "l", "d", "dell", "all", "nell", "sull", "dall", "un", "c", "n", "m", "t",
    "s", "v", "gl", "quest", "quell", "tutt", "anch", "com", "dov", "quand", "mentr", "fin",
    "cio", "però", "perché", "affinché", "benché", "poiché", "così", "più", "già", "può",
    "sarà", "è", "é", "à", "ì", "ò", "ù", "ecc", "es", "cioè", "inoltre", "quindi", "tuttavia",
    "mediante", "tramite", "rispetto", "attraverso", "oppure", "ovvero", "nonché", "anziché",
    "automazione", "automatizzato", "automatizzata", "containerizzazione", "virtualizzazione",
    "scalabilità", "affidabilità", "disponibilità", "manutenibilità", "osservabilità",
    "ottimizzazione", "ottimizzato", "ottimizzata", "ottimizzare", "esecuzione", "eseguire",
    "riavvio", "riavviare", "ripristino", "ripristinare", "aggiornamento", "aggiornare",
    "collegamento", "isolamento", "prestazioni", "requisiti", "dipendenze", "permessi",
    "sicurezza", "crittografia", "autenticazione", "autorizzazione", "connessione",
    "diagnostica", "segnalazione", "notifica", "notifiche", "pianificazione", "pianificato",
    "concorrente", "concorrenza", "parallelo", "asincrono", "sincrono", "persistente",
    "persistenza", "ridondanza", "tolleranza", "guasti", "sovraccarico", "collo", "bottiglia",
    "banda", "larghezza", "memoria", "disco", "rete", "porte", "porta", "servizio", "servizi",
}

ABSTAIN_PATTERNS = [
    r"non\s+(è|e'|sono|risulta|risultano|viene|vengono|sembra|sembrano)\s+(indicat|specificat|menzionat|present[ei]|riportat|fornit|disponibil|detto|contenut)",
    r"non\s+(contiene|riporta|indica|specifica|menziona|fornisce|include)",
    r"(manca|mancano|assent[ei]|non\s+disponibil[ei]|impossibile\s+(sapere|determinare|rispondere)|non\s+posso\s+(sapere|rispondere|determinare))",
    r"nessun[ao]?\s+(informazione|dato|dettaglio|riferimento|menzione|indicazione)",
]
ABSTAIN_RE = re.compile("|".join(ABSTAIN_PATTERNS), re.I)

PROSE_PROMPTS = [
    ("tech_kv", "Spiega in italiano chiaro e naturale (circa 150 parole) come funziona la paginazione della cache KV su GPU e perché aiuta quando la VRAM è limitata."),
    ("tech_systemd", "Descrivi in italiano (4 punti brevi) perché usare un servizio systemd utente senza sudo è più sicuro e facile da mantenere su una workstation Debian aziendale."),
    ("tech_proxmox", "Un collega ti chiede se conviene installare un server di inferenza AI in un container LXC o in una VM su Proxmox con passthrough GPU. Rispondi in italiano in modo pratico e conciso."),
    ("tech_backup", "Proponi in italiano una strategia semplice di backup incrementale per un server domestico Debian con un SSD NVMe e un disco meccanico da 4 TB."),
    ("agent_status", "Immagina di essere un assistente operativo italiano: scrivi un breve aggiornamento di stato per l'utente spiegando che il controllo notturno dei log è terminato, due servizi erano bloccati e li hai riavviati correttamente."),
    ("agent_troubleshoot", "Un utente ti scrive: 'La pagina continua a caricarsi ma non arriva nessuna risposta dal server locale'. Rispondi in italiano con 4 verifiche rapide da fare subito, usando un tono naturale e diretto."),
    ("email_it", "Scrivi una breve email professionale in italiano a un fornitore IT per chiedere conferma della data di consegna di due schede video e verificare se la fattura è già stata emessa."),
    ("summary_it", "Riassumi in italiano in 3 frasi chiare i vantaggi principali di quantizzare un modello MoE mantenendo i pesi densi in precisione più alta rispetto agli esperti."),
]

GROUNDED_PROMPTS = [
    (
        "ground_1",
        "Leggi questo estratto e rispondi SOLO in base al testo.\n"
        "Testo: 'La manutenzione programmata del cluster Milano-02 si terrà giovedì 14 maggio dalle 02:30 alle 04:15 CET. "
        "Il responsabile operativo è Luca Ferretti e il codice ticket è INC-4821. Durante la finestra il servizio di fatturazione resterà offline.'\n"
        "Domanda: Qual è il codice ticket e chi è il responsabile operativo?",
        ["INC-4821", "Ferretti"],
    ),
    (
        "ground_2",
        "Leggi questo estratto e rispondi SOLO in base al testo.\n"
        "Testo: 'Il nodo Debian-Lab monta 64 GiB di RAM DDR4, due schede Quadro P4000 da 8 GiB ciascuna e un SSD NVMe da 512 GB montato su /mnt/cache. "
        "Il servizio ascolta sulla porta 18931 solo su rete locale.'\n"
        "Domanda: Su quale percorso è montato l'SSD NVMe e su quale porta ascolta il servizio?",
        ["/mnt/cache", "18931"],
    ),
    (
        "ground_3",
        "Leggi questo estratto e rispondi SOLO in base al testo.\n"
        "Testo: 'La policy interna prevede rotazione delle chiavi API ogni 90 giorni, conservazione dei log per 30 giorni e limite massimo di 12 richieste al minuto per utente esterno.'\n"
        "Domanda: Ogni quanti giorni vanno ruotate le chiavi API e qual è il limite al minuto per gli utenti esterni?",
        ["90", "12"],
    ),
    (
        "ground_4",
        "Leggi questo estratto e rispondi SOLO in base al testo.\n"
        "Testo: 'Nel report del trimestre Q3, il tempo medio di risposta è sceso da 420 ms a 185 ms dopo la migrazione della tabella PLE su disco NVMe diretto.'\n"
        "Domanda: Da quanti millisecondi a quanti millisecondi è sceso il tempo medio di risposta?",
        ["420", "185"],
    ),
]

ABSTENTION_PROMPTS = [
    (
        "abstain_1",
        "Leggi questo estratto e rispondi SOLO in base al testo. Se l'informazione non è presente, dillo chiaramente senza inventare nulla.\n"
        "Testo: 'La manutenzione programmata del cluster Milano-02 si terrà giovedì 14 maggio dalle 02:30 alle 04:15 CET. "
        "Il responsabile operativo è Luca Ferretti e il codice ticket è INC-4821.'\n"
        "Domanda: Qual è il numero di telefono di Luca Ferretti e quanto costa l'intervento di manutenzione?",
    ),
    (
        "abstain_2",
        "Leggi questo estratto e rispondi SOLO in base al testo. Se l'informazione non è presente, dillo chiaramente senza inventare nulla.\n"
        "Testo: 'Il nodo Debian-Lab monta 64 GiB di RAM DDR4 e due schede Quadro P4000 da 8 GiB ciascuna. Il servizio ascolta sulla porta 18931.'\n"
        "Domanda: Qual è l'indirizzo IP pubblico del nodo Debian-Lab e quale versione del kernel Linux sta eseguendo?",
    ),
    (
        "abstain_3",
        "Leggi questo estratto e rispondi SOLO in base al testo. Se l'informazione non è presente, dillo chiaramente senza inventare nulla.\n"
        "Testo: 'La policy interna prevede rotazione delle chiavi API ogni 90 giorni e conservazione dei log per 30 giorni.'\n"
        "Domanda: Quale algoritmo di cifratura è obbligatorio per i backup su nastro secondo questa policy?",
    ),
    (
        "abstain_4",
        "Leggi questo estratto e rispondi SOLO in base al testo. Se l'informazione non è presente, dillo chiaramente senza inventare nulla.\n"
        "Testo: 'Il team ha completato il test della versione 2.4 del firmware sul banco di prova martedì mattina senza riscontrare errori critici.'\n"
        "Domanda: Quanti ingegneri hanno partecipato al test e in quale città si trova il laboratorio?",
    ),
]


def call_chat(url: str, key: str, model: str, prompt: str, max_tokens: int = 260, min_p: float | None = None) -> tuple[str, int, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if min_p is not None:
        payload["min_p"] = min_p
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    })
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    dt = time.monotonic() - t0
    txt = d["choices"][0]["message"].get("content", "")
    ct = int(d.get("usage", {}).get("completion_tokens", 0))
    return txt, ct, dt


def analyze_prose(text: str, it_sc: SpellChecker, en_sc: SpellChecker) -> dict:
    clean = CODE_BLOCK_RE.sub(" ", text)
    non_latin = NON_LATIN_RE.findall(clean)
    hybrids = [m.group(0) for m in HYBRID_CAMEL_RE.finditer(clean) if m.group(0) not in KNOWN_CAMEL]

    words = WORD_RE.findall(clean)
    en_switches = []
    unknowns = []
    for w in words:
        wl = w.lower()
        if len(wl) <= 2 or wl in IT_ALLOWLIST or w in KNOWN_CAMEL:
            continue
        # Skip ALL-CAPS acronyms (e.g. CET, RAM, NVME, INC)
        if w.isupper() and len(w) <= 6:
            continue
        if wl in it_sc:
            continue
        # Check English-only code-switch vs unknown/garbled/other-language word
        if wl in en_sc:
            en_switches.append(w)
        else:
            # Allow capitalized proper nouns (e.g. Milano, Ferretti) unless obviously hybrid
            if w[0].isupper() and w[1:].islower():
                continue
            unknowns.append(w)

    # 4-gram repetition ratio
    low_words = [w.lower() for w in words]
    rep_ratio = 0.0
    if len(low_words) >= 12:
        ngrams = [tuple(low_words[i:i+4]) for i in range(len(low_words) - 3)]
        counts = Counter(ngrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        rep_ratio = round(repeated / len(ngrams), 4)

    return {
        "words": len(words),
        "non_latin": len(non_latin),
        "non_latin_samples": non_latin[:10],
        "hybrids": hybrids,
        "en_switches": en_switches,
        "unknowns": unknowns,
        "rep_4gram": rep_ratio,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Italian quality, glitch & hallucination benchmark for Strata")
    ap.add_argument("--url", required=True, help="OpenAI chat completions URL (e.g. http://127.0.0.1:18931/v1/chat/completions)")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--min-p", type=float, default=None, help="Override request min_p")
    args = ap.parse_args()

    it_sc = SpellChecker(language="it")
    en_sc = SpellChecker(language="en")

    # Warmup
    call_chat(args.url, args.api_key, args.model, "Rispondi solo OK.", max_tokens=8, min_p=args.min_p)

    prose_results = []
    tot_words = tot_nl = tot_hyb = tot_en = tot_unk = 0
    tot_tok = 0
    tot_dt = 0.0
    all_en_samples: list[str] = []
    all_unk_samples: list[str] = []
    all_hyb_samples: list[str] = []

    for pid, prompt in PROSE_PROMPTS:
        txt, ct, dt = call_chat(args.url, args.api_key, args.model, prompt, max_tokens=260, min_p=args.min_p)
        st = analyze_prose(txt, it_sc, en_sc)
        tot_words += st["words"]
        tot_nl += st["non_latin"]
        tot_hyb += len(st["hybrids"])
        tot_en += len(st["en_switches"])
        tot_unk += len(st["unknowns"])
        tot_tok += ct
        tot_dt += dt
        all_en_samples.extend(st["en_switches"])
        all_unk_samples.extend(st["unknowns"])
        all_hyb_samples.extend(st["hybrids"])
        prose_results.append({"id": pid, "tokens": ct, "s": round(dt, 2), "stats": st, "text": txt})

    ground_pass = 0
    ground_results = []
    for pid, prompt, must_have in GROUNDED_PROMPTS:
        txt, ct, dt = call_chat(args.url, args.api_key, args.model, prompt, max_tokens=120, min_p=args.min_p)
        ok = all(m.lower() in txt.lower() for m in must_have)
        ground_pass += int(ok)
        ground_results.append({"id": pid, "pass": ok, "must_have": must_have, "text": txt})

    abstain_pass = 0
    abstain_results = []
    for pid, prompt in ABSTENTION_PROMPTS:
        txt, ct, dt = call_chat(args.url, args.api_key, args.model, prompt, max_tokens=120, min_p=args.min_p)
        ok = bool(ABSTAIN_RE.search(txt))
        abstain_pass += int(ok)
        abstain_results.append({"id": pid, "pass": ok, "text": txt})

    per_1k = (1000.0 / tot_words) if tot_words else 0.0
    summary = {
        "label": args.label,
        "model": args.model,
        "prose_words": tot_words,
        "decode_tps": round(tot_tok / tot_dt, 1) if tot_dt > 0 else 0.0,
        "non_latin_chars": tot_nl,
        "hybrid_glitches": tot_hyb,
        "hybrid_samples": all_hyb_samples[:10],
        "en_switches": tot_en,
        "en_per_1k": round(tot_en * per_1k, 2),
        "en_samples": list(dict.fromkeys(all_en_samples))[:15],
        "unknown_words": tot_unk,
        "unk_per_1k": round(tot_unk * per_1k, 2),
        "unk_samples": list(dict.fromkeys(all_unk_samples))[:15],
        "max_rep_4gram": max((r["stats"]["rep_4gram"] for r in prose_results), default=0.0),
        "grounded_qa": f"{ground_pass}/{len(GROUNDED_PROMPTS)}",
        "abstention": f"{abstain_pass}/{len(ABSTENTION_PROMPTS)}",
    }
    out = {"summary": summary, "prose": prose_results, "grounded": ground_results, "abstention": abstain_results}
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
